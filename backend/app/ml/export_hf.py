import argparse
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
from safetensors.numpy import load_file, save_file

ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"
JSON_MODEL_PATH = ARTIFACTS_DIR / "risk_model.json"
SAFETENSORS_PATH = ARTIFACTS_DIR / "aegisledger_fraud_mlp.safetensors"
MODEL_CARD_PATH = ARTIFACTS_DIR / "README.md"


def export_safetensors_bundle() -> dict[str, Any]:
    """Convert trained FraudMLP weights into Hugging Face safetensors + Model Card."""
    if not JSON_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Missing {JSON_MODEL_PATH}. Run `python -m app.ml.train_models` first."
        )

    artifact = json.loads(JSON_MODEL_PATH.read_text(encoding="utf-8"))
    tensors: dict[str, np.ndarray] = {
        "scaler.mean": np.array(artifact["scaler_mean"], dtype=np.float32),
        "scaler.std": np.array(artifact["scaler_std"], dtype=np.float32),
    }

    for idx, layer in enumerate(artifact["layers"]):
        tensors[f"mlp.layer_{idx}.weight"] = np.array(layer["weight"], dtype=np.float32)
        tensors[f"mlp.layer_{idx}.bias"] = np.array(layer["bias"], dtype=np.float32)

    mlp_metrics = artifact["metrics"]["pytorch_mlp"]
    metadata = {
        "framework": "pytorch_to_safetensors",
        "model_name": "AegisLedger-FraudMLP-v1",
        "trained_at": str(artifact["trained_at"]),
        "feature_count": str(len(artifact["feature_names"])),
        "feature_names": json.dumps(artifact["feature_names"]),
        "roc_auc": str(mlp_metrics["roc_auc"]),
        "pr_auc": str(mlp_metrics["pr_auc"]),
        "brier_score": str(mlp_metrics["brier_score"]),
    }

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(SAFETENSORS_PATH), metadata=metadata)

    # Verify lossless round-trip parity
    reloaded = load_file(str(SAFETENSORS_PATH))
    max_diff = max(float(np.max(np.abs(tensors[k] - reloaded[k]))) for k in tensors)
    assert max_diff < 1e-6, f"Safetensors round-trip mismatch: {max_diff}"

    lgbm_metrics = artifact["metrics"]["lightgbm_baseline"]
    model_card = f"""---
language:
- en
license: mit
library_name: safetensors
tags:
- fintech
- fraud-detection
- credit-risk
- pytorch
- tabular-mlp
- aegisledger
metrics:
- roc_auc
- average_precision
- brier_score
---

# AegisLedger FraudMLP (`aegisledger_fraud_mlp.safetensors`)

Lightweight PyTorch Tabular MLP trained on SQL transaction velocity features, credit ratios, and 2-hop NetworkX identity-graph features for **AegisLedger** (fintech risk, fraud-ring detection, and credit underwriting platform).

## Architecture
- **Input:** {len(artifact["feature_names"])} standardized SQL + 2-hop identity graph features
- **Layers:** `Linear({len(artifact["feature_names"])}, 32) -> ReLU -> Dropout(0.2) -> Linear(32, 16) -> ReLU -> Linear(16, 1)`
- **Export Format:** Hugging Face `safetensors` (`float32`), parity verified to `< 1e-6`

## Evaluation Metrics (Holdout Split)

| Model | ROC-AUC | PR-AUC | Brier Score |
| :--- | :---: | :---: | :---: |
| **PyTorch FraudMLP (`safetensors`)** | {mlp_metrics["roc_auc"]} | {mlp_metrics["pr_auc"]} | {mlp_metrics["brier_score"]} |
| **LightGBM Baseline** | {lgbm_metrics["roc_auc"]} | {lgbm_metrics["pr_auc"]} | {lgbm_metrics["brier_score"]} |

## Feature Schema
`{", ".join(artifact["feature_names"])}`
"""
    MODEL_CARD_PATH.write_text(model_card.strip() + "\n", encoding="utf-8")

    return {
        "safetensors_path": str(SAFETENSORS_PATH),
        "model_card_path": str(MODEL_CARD_PATH),
        "size_bytes": SAFETENSORS_PATH.stat().st_size,
        "tensor_count": len(tensors),
        "round_trip_max_diff": round(max_diff, 8),
        "metrics": mlp_metrics,
    }


def push_model_to_hub(repo_id: str, token: str | None = None) -> str:
    """Upload safetensors weights, JSON metadata, and Model Card to Hugging Face Hub."""
    from huggingface_hub import HfApi

    hf_token = token or os.getenv("HF_TOKEN", "").strip()
    if not hf_token:
        raise ValueError(
            "Set HF_TOKEN in backend/.env or pass --token to push to Hugging Face Hub."
        )

    api = HfApi(token=hf_token)
    api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True)
    for file_path in (SAFETENSORS_PATH, JSON_MODEL_PATH, MODEL_CARD_PATH):
        api.upload_file(
            path_or_fileobj=str(file_path),
            path_in_repo=file_path.name,
            repo_id=repo_id,
            repo_type="model",
        )
    return f"https://huggingface.co/{repo_id}"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export AegisLedger PyTorch model to HF safetensors."
    )
    parser.add_argument(
        "--push", action="store_true", help="Upload model bundle to Hugging Face Hub"
    )
    parser.add_argument(
        "--repo-id",
        type=str,
        default="",
        help="HF repo id, e.g. user/aegisledger-fraud-mlp",
    )
    args = parser.parse_args()

    summary = export_safetensors_bundle()
    print("Exported Hugging Face safetensors bundle:")
    print(json.dumps(summary, indent=2))

    if args.push:
        if not args.repo_id:
            raise SystemExit(
                "Provide --repo-id <hf-username>/aegisledger-fraud-mlp with --push"
            )
        url = push_model_to_hub(args.repo_id)
        print("Published model to Hugging Face Hub:", url)


if __name__ == "__main__":
    main()
