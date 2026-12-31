from datetime import datetime, timedelta, timezone
from typing import Any

import networkx as nx
from sqlalchemy import case, func, select
from sqlalchemy.orm import Session

from app.core.models import Merchant, Transaction, User
from app.graph.engine import analyze_entity_graph

HIGH_RISK_MCCS = {"Digital Gift Cards", "Travel & Ticketing"}


def _ledger_cutoff_72h(db: Session) -> datetime:
    """Anchor the 72h window to the latest ledger transaction so demo data never ages out."""
    latest_ts = db.scalar(select(func.max(Transaction.created_at)))
    anchor = latest_ts if latest_ts is not None else datetime.now(timezone.utc)
    return anchor - timedelta(hours=72)


def extract_user_features(
    db: Session,
    user_id: str,
    graph: nx.Graph | None = None,
) -> dict[str, Any]:
    """Combine SQL transaction velocity, credit ratios, and 2-hop graph features for a user."""
    user = db.get(User, user_id)
    if user is None:
        raise ValueError(f"User not found: {user_id}")

    cutoff_72h = _ledger_cutoff_72h(db)

    row = db.execute(
        select(
            func.count(Transaction.id).label("txn_count_total"),
            func.coalesce(func.sum(Transaction.amount), 0.0).label("txn_volume_total"),
            func.coalesce(func.avg(Transaction.amount), 0.0).label("avg_txn_amount"),
            func.coalesce(func.max(Transaction.amount), 0.0).label("max_txn_amount"),
            func.coalesce(
                func.sum(case((Transaction.created_at >= cutoff_72h, 1), else_=0)), 0
            ).label("txn_count_72h"),
            func.coalesce(
                func.sum(
                    case(
                        (Transaction.created_at >= cutoff_72h, Transaction.amount),
                        else_=0.0,
                    )
                ),
                0.0,
            ).label("txn_volume_72h"),
            func.coalesce(
                func.sum(case((Transaction.status == "chargeback", 1), else_=0)), 0
            ).label("chargeback_count"),
            func.coalesce(
                func.sum(case((Transaction.channel == "instant_transfer", 1), else_=0)),
                0,
            ).label("instant_transfer_count"),
        ).where(Transaction.user_id == user_id)
    ).one()

    txn_total = int(row.txn_count_total or 0)
    vol_total = float(row.txn_volume_total or 0.0)
    vol_72h = float(row.txn_volume_72h or 0.0)
    cb_count = int(row.chargeback_count or 0)
    instant_count = int(row.instant_transfer_count or 0)

    graph_info = analyze_entity_graph(db, user_id, graph=graph)

    numeric_features = {
        "account_age_days": float(user.account_age_days),
        "kyc_verified": 1.0 if user.kyc_status == "verified" else 0.0,
        "annual_income": float(user.annual_income),
        "credit_limit": float(user.credit_limit),
        "credit_utilization": round(
            user.current_balance / max(user.credit_limit, 1.0), 4
        ),
        "debt_to_income": round(user.current_balance / max(user.annual_income, 1.0), 4),
        "late_payments_12m": float(user.late_payments_12m),
        "txn_count_total": float(txn_total),
        "txn_volume_total": round(vol_total, 2),
        "avg_txn_amount": round(float(row.avg_txn_amount or 0.0), 2),
        "max_txn_amount": round(float(row.max_txn_amount or 0.0), 2),
        "txn_count_72h": float(row.txn_count_72h or 0),
        "txn_volume_72h": round(vol_72h, 2),
        "velocity_spike_ratio": round(vol_72h / max(vol_total, 1.0), 4),
        "chargeback_ratio": round(cb_count / max(txn_total, 1), 4),
        "instant_transfer_ratio": round(instant_count / max(txn_total, 1), 4),
        "identity_component_size": float(graph_info["identity_component_size"]),
        "linked_confirmed_fraud_2hop": float(graph_info["linked_confirmed_fraud_2hop"]),
        "shared_device_accounts": float(graph_info["shared_device_accounts"]),
        "shared_ip_accounts": float(graph_info["shared_ip_accounts"]),
        "shared_bank_accounts": float(graph_info["shared_bank_accounts"]),
    }

    return {
        "entity_id": user.id,
        "entity_type": "user",
        "name": user.full_name,
        "features": numeric_features,
        "graph": graph_info,
    }


def extract_merchant_features(
    db: Session,
    merchant_id: str,
    graph: nx.Graph | None = None,
) -> dict[str, Any]:
    """Combine merchant ledger telemetry and 2-hop bank-link graph features."""
    merchant = db.get(Merchant, merchant_id)
    if merchant is None:
        raise ValueError(f"Merchant not found: {merchant_id}")

    cutoff_72h = _ledger_cutoff_72h(db)

    row = db.execute(
        select(
            func.count(Transaction.id).label("txn_count_total"),
            func.coalesce(func.sum(Transaction.amount), 0.0).label("txn_volume_total"),
            func.coalesce(
                func.sum(case((Transaction.created_at >= cutoff_72h, 1), else_=0)), 0
            ).label("txn_count_72h"),
            func.coalesce(
                func.sum(case((Transaction.status == "chargeback", 1), else_=0)), 0
            ).label("observed_chargebacks"),
            func.count(func.distinct(Transaction.user_id)).label("unique_buyers"),
        ).where(Transaction.merchant_id == merchant_id)
    ).one()

    txn_total = int(row.txn_count_total or 0)
    obs_cb = int(row.observed_chargebacks or 0)
    graph_info = analyze_entity_graph(db, merchant_id, graph=graph)

    numeric_features = {
        "account_age_days": float(merchant.account_age_days),
        "monthly_gmv": float(merchant.monthly_gmv),
        "chargeback_rate": float(merchant.chargeback_rate),
        "refund_rate": float(merchant.refund_rate),
        "avg_fulfillment_days": float(merchant.avg_fulfillment_days),
        "reserve_pct": float(merchant.reserve_pct),
        "high_risk_mcc": 1.0 if merchant.mcc_category in HIGH_RISK_MCCS else 0.0,
        "txn_count_total": float(txn_total),
        "txn_volume_total": round(float(row.txn_volume_total or 0.0), 2),
        "txn_count_72h": float(row.txn_count_72h or 0),
        "observed_chargeback_ratio": round(obs_cb / max(txn_total, 1), 4),
        "unique_buyers": float(row.unique_buyers or 0),
        "identity_component_size": float(graph_info["identity_component_size"]),
        "linked_confirmed_fraud_2hop": float(graph_info["linked_confirmed_fraud_2hop"]),
        "shared_bank_accounts": float(graph_info["shared_bank_accounts"]),
    }

    return {
        "entity_id": merchant.id,
        "entity_type": "merchant",
        "name": merchant.business_name,
        "mcc_category": merchant.mcc_category,
        "features": numeric_features,
        "graph": graph_info,
    }
