import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from lightgbm import LGBMClassifier
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sqlalchemy import select
from torch import nn

from app.core.db import SessionLocal
from app.core.models import User
from app.graph.engine import build_identity_graph
from app.ml.features import extract_user_features

USER_FEATURE_NAMES = [
    "account_age_days",
    "kyc_verified",
    "annual_income",
    "credit_limit",
    "credit_utilization",
    "debt_to_income",
    "late_payments_12m",
    "txn_count_total",
    "txn_volume_total",
    "avg_txn_amount",
    "max_txn_amount",
    "txn_count_72h",
    "txn_volume_72h",
    "velocity_spike_ratio",
    "chargeback_ratio",
    "instant_transfer_ratio",
    "identity_component_size",
    "linked_confirmed_fraud_2hop",
    "shared_device_accounts",
    "shared_ip_accounts",
    "shared_bank_accounts",
]

ARTIFACT_PATH = Path(__file__).resolve().parent / "artifacts" / "risk_model.json"


class FraudMLP(nn.Module):
    def __init__(self, in_features: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def numpy_mlp_predict(x_scaled: np.ndarray, weights: list[dict]) -> np.ndarray:
    """Exact NumPy forward pass matching FraudMLP in eval mode."""
    h = x_scaled
    for idx, layer in enumerate(weights):
        w = np.array(layer["weight"], dtype=np.float32)
        b = np.array(layer["bias"], dtype=np.float32)
        h = h @ w.T + b
        if idx < len(weights) - 1:
            h = np.maximum(0.0, h)  # ReLU
    logits = np.clip(h.squeeze(-1), -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-logits))


def train_and_export() -> None:
    np.random.seed(42)
    torch.manual_seed(42)

    db = SessionLocal()
    try:
        users = db.scalars(select(User).order_by(User.id)).all()
        print(
            f"Extracting SQL + 2-hop graph features for {len(users)} users from Neon..."
        )
        graph = build_identity_graph(db)

        rows: list[list[float]] = []
        labels: list[int] = []

        for u in users:
            extracted = extract_user_features(db, u.id, graph=graph)
            feats = extracted["features"]
            rows.append([float(feats[name]) for name in USER_FEATURE_NAMES])
            # Label 1 for fraudulent archetypes (mule_ring, bust_out), 0 for clean
            labels.append(0 if u.risk_archetype == "clean" else 1)
    finally:
        db.close()

    X = np.array(rows, dtype=np.float32)
    y = np.array(labels, dtype=np.int64)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    # Standardize using training statistics only (prevents data leakage)
    mean = X_train.mean(axis=0)
    std = np.where(X_train.std(axis=0) < 1e-6, 1.0, X_train.std(axis=0))
    X_train_s = (X_train - mean) / std
    X_test_s = (X_test - mean) / std

    # 1. Train PyTorch Tabular MLP with class-imbalance pos_weight
    pos_weight = torch.tensor(
        [(y_train == 0).sum() / max((y_train == 1).sum(), 1)], dtype=torch.float32
    )
    model = FraudMLP(in_features=len(USER_FEATURE_NAMES))
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01, weight_decay=1e-3)

    x_tr_t = torch.tensor(X_train_s, dtype=torch.float32)
    y_tr_t = torch.tensor(y_train, dtype=torch.float32)
    x_te_t = torch.tensor(X_test_s, dtype=torch.float32)

    model.train()
    for _epoch in range(180):
        optimizer.zero_grad()
        logits = model(x_tr_t)
        loss = criterion(logits, y_tr_t)
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        torch_probs = torch.sigmoid(model(x_te_t)).numpy()

    # Export linear layers to JSON and verify exact parity with NumPy
    linear_layers = [m for m in model.net if isinstance(m, nn.Linear)]
    exported_weights = [
        {
            "weight": layer.weight.detach().cpu().numpy().tolist(),
            "bias": layer.bias.detach().cpu().numpy().tolist(),
        }
        for layer in linear_layers
    ]
    numpy_probs = numpy_mlp_predict(X_test_s, exported_weights)
    max_diff = float(np.max(np.abs(torch_probs - numpy_probs)))
    assert max_diff < 1e-5, f"PyTorch/NumPy parity mismatch: {max_diff}"

    # 2. Train LightGBM Challenger Baseline
    lgbm = LGBMClassifier(
        n_estimators=60,
        max_depth=4,
        learning_rate=0.08,
        min_child_samples=5,
        class_weight="balanced",
        random_state=42,
        verbose=-1,
    )
    lgbm.fit(X_train, y_train)
    lgbm_probs = lgbm.predict_proba(X_test)[:, 1]

    metrics = {
        "train_samples": int(len(y_train)),
        "test_samples": int(len(y_test)),
        "positive_rate": round(float(y.mean()), 4),
        "pytorch_mlp": {
            "roc_auc": round(float(roc_auc_score(y_test, torch_probs)), 4),
            "pr_auc": round(float(average_precision_score(y_test, torch_probs)), 4),
            "brier_score": round(float(brier_score_loss(y_test, torch_probs)), 4),
            "numpy_parity_max_diff": round(max_diff, 8),
        },
        "lightgbm_baseline": {
            "roc_auc": round(float(roc_auc_score(y_test, lgbm_probs)), 4),
            "pr_auc": round(float(average_precision_score(y_test, lgbm_probs)), 4),
            "brier_score": round(float(brier_score_loss(y_test, lgbm_probs)), 4),
        },
    }

    artifact = {
        "model_type": "pytorch_mlp_numpy_export",
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "feature_names": USER_FEATURE_NAMES,
        "scaler_mean": mean.tolist(),
        "scaler_std": std.tolist(),
        "layers": exported_weights,
        "metrics": metrics,
    }

    ARTIFACT_PATH.parent.mkdir(parents=True, exist_ok=True)
    ARTIFACT_PATH.write_text(json.dumps(artifact, indent=2), encoding="utf-8")

    print("\nTraining complete! Saved artifact to:", ARTIFACT_PATH)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    train_and_export()
