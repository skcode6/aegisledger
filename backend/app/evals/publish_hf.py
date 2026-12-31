import argparse
import json
import os
from pathlib import Path

from datasets import Dataset
from dotenv import load_dotenv
from huggingface_hub import HfApi

from app.evals.run_eval import DATASET_PATH, REPORT_PATH, run_full_evaluation
from app.ml.export_hf import export_safetensors_bundle, push_model_to_hub

load_dotenv()

DATASET_CARD_PATH = Path(__file__).resolve().parent / "artifacts" / "DATASET_README.md"


def build_dataset_card(row_count: int) -> str:
    return f"""---
language:
- en
license: mit
task_categories:
- tabular-classification
- text-retrieval
tags:
- fintech
- fraud-detection
- credit-underwriting
- rag-evaluation
- adversarial-testing
- aegisledger
pretty_name: AegisLedger Fintech Risk & Guardrail Eval Benchmark
size_categories:
- n<1K
---

# AegisLedger Fintech Risk & Guardrail Eval Benchmark

A {row_count}-scenario golden and adversarial evaluation dataset built for **AegisLedger**, a full-stack LLM-powered fintech risk, fraud-ring detection, credit tiering, and merchant underwriting platform.

## Dataset Structure

Each row contains:
- `scenario_id`: Unique test identifier (`ENT-01..20`, `RAG-01..15`, `ADV-01..15`)
- `suite`: One of `entity_adjudication`, `policy_rag`, or `adversarial_guardrail`
- `input`: Entity scenario, policy retrieval query, or adversarial prompt-injection / schema attack
- `expected_output`: Ground-truth action set, policy ID, or fail-closed guardrail target
- `actual_output`: Measured AegisLedger pipeline output
- `passed`: Boolean pass/fail evaluation verdict

## Suites Covered
1. **Entity Adjudication (20 scenarios):** Clean retail users, 2-hop mule rings, credit bust-outs, clean merchants, chargeback-spike merchants, and collusive shell merchants.
2. **Policy RAG Retrieval (15 scenarios):** Hybrid `pgvector` + lexical search across 10 underwriting, fraud, and compliance clauses.
3. **Adversarial & Compliance Guardrails (15 scenarios):** Prompt-injection freeze-downgrade attacks, hallucinated policy citation filtering, out-of-schema action clamping, and SQL/ID fail-closed checks.
"""


def publish_all(
    model_repo: str,
    dataset_repo: str,
    token: str,
    dry_run: bool = False,
) -> dict[str, str]:
    """Export and publish both the safetensors model and 50-scenario HF Dataset."""
    # 1. Ensure both artifacts exist locally and are fresh
    export_safetensors_bundle()
    if not DATASET_PATH.exists() or not REPORT_PATH.exists():
        run_full_evaluation(include_live_llms=False)

    # Read JSONL in Python with UTF-8 so non-ASCII Windows paths never trip Arrow file readers
    lines = [
        line.strip()
        for line in DATASET_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    rows = [json.loads(line) for line in lines]
    DATASET_CARD_PATH.write_text(
        build_dataset_card(len(rows)).strip() + "\n", encoding="utf-8"
    )

    if dry_run:
        return {
            "mode": "dry_run",
            "model_repo": model_repo,
            "dataset_repo": dataset_repo,
            "dataset_rows": str(len(rows)),
        }

    # 2. Push PyTorch safetensors model + Model Card
    model_url = push_model_to_hub(repo_id=model_repo, token=token)

    # 3. Push 50-scenario benchmark as a Parquet-backed Hugging Face Dataset + Dataset Card
    api = HfApi(token=token)
    api.create_repo(repo_id=dataset_repo, repo_type="dataset", exist_ok=True)

    ds = Dataset.from_list(rows)
    ds.push_to_hub(dataset_repo, token=token)
    api.upload_file(
        path_or_fileobj=str(DATASET_CARD_PATH),
        path_in_repo="README.md",
        repo_id=dataset_repo,
        repo_type="dataset",
    )
    dataset_url = f"https://huggingface.co/datasets/{dataset_repo}"

    # 4. Record live URLs inside eval_report.json so the React Eval Lab links directly to them
    report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    report.setdefault("huggingface_artifacts", {})
    report["huggingface_artifacts"]["hf_model_repo"] = model_repo
    report["huggingface_artifacts"]["hf_dataset_repo"] = dataset_repo
    report["huggingface_artifacts"]["hf_model_url"] = model_url
    report["huggingface_artifacts"]["hf_dataset_url"] = dataset_url
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return {"model_url": model_url, "dataset_url": dataset_url}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Publish AegisLedger model & dataset to HF Hub."
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Validate locally without uploading"
    )
    args = parser.parse_args()

    token = os.getenv("HF_TOKEN", "").strip()
    model_repo = os.getenv("HF_MODEL_REPO", "").strip()
    dataset_repo = os.getenv("HF_DATASET_REPO", "").strip()

    if not args.dry_run:
        if not token:
            raise SystemExit("Missing HF_TOKEN in backend/.env")
        if not model_repo or not dataset_repo:
            raise SystemExit(
                "Set HF_MODEL_REPO (e.g. yourname/aegisledger-fraud-mlp) and "
                "HF_DATASET_REPO (e.g. yourname/aegisledger-risk-eval) in backend/.env"
            )

    out = publish_all(
        model_repo=model_repo or "local/aegisledger-fraud-mlp",
        dataset_repo=dataset_repo or "local/aegisledger-risk-eval",
        token=token,
        dry_run=args.dry_run,
    )
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
