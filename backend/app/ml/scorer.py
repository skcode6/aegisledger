import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from sqlalchemy.orm import Session

from app.ml.features import extract_merchant_features, extract_user_features

ARTIFACT_PATH = Path(__file__).resolve().parent / "artifacts" / "risk_model.json"


@lru_cache(maxsize=1)
def load_model_artifact() -> dict[str, Any]:
    if not ARTIFACT_PATH.exists():
        raise FileNotFoundError(
            f"Risk model artifact not found at {ARTIFACT_PATH}. "
            "Run `python -m app.ml.train_models` first."
        )
    return json.loads(ARTIFACT_PATH.read_text(encoding="utf-8"))


def _predict_mlp_prob(features: dict[str, float]) -> tuple[float, list[dict[str, Any]]]:
    artifact = load_model_artifact()
    names: list[str] = artifact["feature_names"]
    mean = np.array(artifact["scaler_mean"], dtype=np.float32)
    std = np.array(artifact["scaler_std"], dtype=np.float32)

    x_raw = np.array([float(features[n]) for n in names], dtype=np.float32)
    x_scaled = (x_raw - mean) / std

    h = x_scaled
    layers = artifact["layers"]
    for idx, layer in enumerate(layers):
        w = np.array(layer["weight"], dtype=np.float32)
        b = np.array(layer["bias"], dtype=np.float32)
        h = h @ w.T + b
        if idx < len(layers) - 1:
            h = np.maximum(0.0, h)

    logit = float(np.clip(h[0], -30.0, 30.0))
    prob = float(1.0 / (1.0 + np.exp(-logit)))

    # Surface the strongest positive risk anomalies for explainability
    risk_indicators = [
        ("linked_confirmed_fraud_2hop", "2-hop links to confirmed fraud"),
        ("shared_bank_accounts", "Accounts sharing linked bank"),
        ("shared_device_accounts", "Accounts sharing device fingerprint"),
        ("velocity_spike_ratio", "72h spend share of total volume"),
        ("credit_utilization", "Credit line utilization"),
        ("late_payments_12m", "Late payments (12m)"),
        ("chargeback_ratio", "Historical chargeback ratio"),
        ("instant_transfer_ratio", "Instant transfer ratio"),
    ]
    drivers: list[dict[str, Any]] = []
    for key, label in risk_indicators:
        idx = names.index(key)
        z_score = float(x_scaled[idx])
        if z_score > 0.75:
            drivers.append(
                {
                    "feature": key,
                    "label": label,
                    "value": round(float(features[key]), 4),
                    "z_score": round(z_score, 2),
                }
            )
    drivers.sort(key=lambda d: d["z_score"], reverse=True)
    return round(prob, 4), drivers[:4]


def _score_credit_tier(
    features: dict[str, float], fraud_prob: float, fraud_ring: bool
) -> tuple[int, str]:
    score = 765.0
    util = features["credit_utilization"]
    if util > 0.30:
        score -= (util - 0.30) * 260.0
    score -= features["late_payments_12m"] * 48.0
    score -= max(0.0, features["debt_to_income"] - 0.15) * 180.0
    if features["account_age_days"] < 90:
        score -= 45.0
    if features["kyc_verified"] < 1.0:
        score -= 70.0
    if (
        features["account_age_days"] >= 365
        and features["late_payments_12m"] == 0
        and util < 0.35
    ):
        score += 35.0
    if fraud_ring or fraud_prob >= 0.70:
        score = min(score, 510.0)

    credit_score = int(max(300, min(850, round(score))))
    if credit_score >= 760:
        tier = "A"
    elif credit_score >= 700:
        tier = "B"
    elif credit_score >= 640:
        tier = "C"
    elif credit_score >= 580:
        tier = "D"
    else:
        tier = "E"
    return credit_score, tier


def score_user(db: Session, user_id: str) -> dict[str, Any]:
    extracted = extract_user_features(db, user_id)
    feats = extracted["features"]
    graph_info = extracted["graph"]

    fraud_prob, risk_drivers = _predict_mlp_prob(feats)
    fraud_ring = bool(graph_info["fraud_ring_flag"])
    credit_score, credit_tier = _score_credit_tier(feats, fraud_prob, fraud_ring)

    if fraud_ring or fraud_prob >= 0.75:
        action = "freeze_account"
        products = []
    elif fraud_prob >= 0.35 or credit_tier == "E":
        action = "manual_review"
        products = ["Secured Credit Builder (Post-Review)"]
    else:
        action = "approve"
        if credit_tier in ("A", "B"):
            products = [
                "Aegis Cashback Credit Line ($15k)",
                "Pay-in-4 BNPL (0% APR)",
                "Instant Wallet Transfers",
            ]
        elif credit_tier == "C":
            products = ["Pay-in-4 BNPL (Standard Limit)", "Standard Wallet Transfers"]
        else:
            products = ["Secured Credit Builder Card"]

    return {
        "entity_id": extracted["entity_id"],
        "entity_type": "user",
        "name": extracted["name"],
        "fraud_prob": fraud_prob,
        "credit_score": credit_score,
        "credit_tier": credit_tier,
        "recommended_action": action,
        "eligible_products": products,
        "risk_drivers": risk_drivers,
        "features": feats,
        "graph": graph_info,
    }


def score_merchant(db: Session, merchant_id: str) -> dict[str, Any]:
    extracted = extract_merchant_features(db, merchant_id)
    feats = extracted["features"]
    graph_info = extracted["graph"]
    fraud_ring = bool(graph_info["fraud_ring_flag"])

    # Transparent weighted log-odds risk model calibrated to card-network thresholds
    logit = -3.1
    logit += min(feats["chargeback_rate"] / 0.01, 5.0) * 0.95
    logit += min(feats["refund_rate"] / 0.05, 4.0) * 0.45
    logit += max(0.0, feats["avg_fulfillment_days"] - 4.0) * 0.18
    logit += 0.85 if feats["high_risk_mcc"] > 0 else 0.0
    logit += 0.90 if feats["account_age_days"] < 60 else 0.0
    logit += 2.60 if fraud_ring else 0.0

    seller_risk_prob = round(
        float(1.0 / (1.0 + np.exp(-np.clip(logit, -20.0, 20.0)))), 4
    )

    drivers: list[dict[str, Any]] = []
    if feats["linked_confirmed_fraud_2hop"] > 0:
        drivers.append(
            {
                "feature": "linked_confirmed_fraud_2hop",
                "label": "Bank linked to confirmed fraud ring",
                "value": int(feats["linked_confirmed_fraud_2hop"]),
                "z_score": 4.0,
            }
        )
    if feats["chargeback_rate"] >= 0.01:
        drivers.append(
            {
                "feature": "chargeback_rate",
                "label": "Chargeback rate exceeds 1.0% network limit",
                "value": round(feats["chargeback_rate"] * 100, 2),
                "z_score": round(feats["chargeback_rate"] / 0.01, 2),
            }
        )
    if feats["avg_fulfillment_days"] >= 6.0:
        drivers.append(
            {
                "feature": "avg_fulfillment_days",
                "label": "Delayed order fulfillment (days)",
                "value": feats["avg_fulfillment_days"],
                "z_score": round(feats["avg_fulfillment_days"] / 3.0, 2),
            }
        )
    if feats["high_risk_mcc"] > 0:
        drivers.append(
            {
                "feature": "high_risk_mcc",
                "label": f"Elevated-risk MCC ({extracted['mcc_category']})",
                "value": 1,
                "z_score": 1.8,
            }
        )

    if fraud_ring or seller_risk_prob >= 0.80:
        action = "freeze_payouts"
        products = []
    elif feats["chargeback_rate"] >= 0.015 or seller_risk_prob >= 0.50:
        action = "rolling_reserve_15pct"
        products = ["Standard T+5 Settlement (15% Rolling Reserve)"]
    elif seller_risk_prob >= 0.30:
        action = "manual_review"
        products = ["Standard T+2 Settlement"]
    else:
        action = "approve"
        products = [
            "Instant Merchant Payouts",
            "Aegis Working Capital Line ($50k)",
            "Chargeback Protection Add-on",
        ]

    return {
        "entity_id": extracted["entity_id"],
        "entity_type": "merchant",
        "name": extracted["name"],
        "mcc_category": extracted["mcc_category"],
        "seller_risk_prob": seller_risk_prob,
        "recommended_action": action,
        "eligible_products": products,
        "risk_drivers": drivers[:4],
        "features": feats,
        "graph": graph_info,
    }
