import time

from fastapi import Depends, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import func, select, text
from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.db import get_db
from app.core.models import EntityEdge, Merchant, Transaction, User
from app.ml.scorer import load_model_artifact, score_merchant, score_user

app = FastAPI(
    title=settings.app_name,
    version="0.1.0",
    description="Enterprise Merchant Risk, Fraud & Credit Intelligence Platform",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health_check(db: Session = Depends(get_db)) -> dict:
    start = time.perf_counter()
    db.execute(text("SELECT 1"))
    latency_ms = round((time.perf_counter() - start) * 1000, 1)

    return {
        "status": "ok",
        "service": settings.app_name,
        "env": settings.app_env,
        "db_latency_ms": latency_ms,
        "counts": {
            "users": db.scalar(select(func.count(User.id))) or 0,
            "merchants": db.scalar(select(func.count(Merchant.id))) or 0,
            "transactions": db.scalar(select(func.count(Transaction.id))) or 0,
            "graph_edges": db.scalar(select(func.count(EntityEdge.id))) or 0,
        },
    }


@app.get("/api/v1/entities/sample")
def sample_entities(db: Session = Depends(get_db)) -> dict:
    """Return a rich mix of clean and high-risk entities for the Risk Workbench."""
    curated_user_ids = [
        "USR-0001",
        "USR-0004",
        "USR-0010",
        "USR-0018",
        "USR-0025",
        "USR-0181",
        "USR-0183",
        "USR-0186",
        "USR-0188",
        "USR-0192",
        "USR-0196",
        "USR-0197",
        "USR-0201",
        "USR-0205",
        "USR-0209",
    ]
    curated_merchant_ids = [
        "MRC-001",
        "MRC-003",
        "MRC-005",
        "MRC-009",
        "MRC-014",
        "MRC-022",
        "MRC-033",
        "MRC-034",
        "MRC-035",
        "MRC-036",
        "MRC-037",
        "MRC-038",
        "MRC-039",
        "MRC-040",
    ]

    users = db.scalars(
        select(User).where(User.id.in_(curated_user_ids)).order_by(User.id)
    ).all()
    merchants = db.scalars(
        select(Merchant)
        .where(Merchant.id.in_(curated_merchant_ids))
        .order_by(Merchant.id)
    ).all()

    return {
        "users": [
            {
                "id": u.id,
                "full_name": u.full_name,
                "email": u.email,
                "kyc_status": u.kyc_status,
                "account_age_days": u.account_age_days,
                "annual_income": u.annual_income,
                "credit_limit": u.credit_limit,
                "current_balance": u.current_balance,
                "late_payments_12m": u.late_payments_12m,
                "is_confirmed_fraud": u.is_confirmed_fraud,
                "risk_archetype": u.risk_archetype,
            }
            for u in users
        ],
        "merchants": [
            {
                "id": m.id,
                "business_name": m.business_name,
                "mcc_category": m.mcc_category,
                "account_age_days": m.account_age_days,
                "monthly_gmv": m.monthly_gmv,
                "chargeback_rate": m.chargeback_rate,
                "refund_rate": m.refund_rate,
                "avg_fulfillment_days": m.avg_fulfillment_days,
                "reserve_pct": m.reserve_pct,
                "is_high_risk": m.is_high_risk,
                "risk_archetype": m.risk_archetype,
            }
            for m in merchants
        ],
    }


@app.get("/api/v1/score/{entity_type}/{entity_id}")
def score_entity(
    entity_type: str,
    entity_id: str,
    db: Session = Depends(get_db),
) -> dict:
    """Run real-time SQL velocity, 2-hop graph detection, and PyTorch ML scoring."""
    et = entity_type.lower().strip()
    try:
        if et == "user":
            return score_user(db, entity_id)
        if et == "merchant":
            return score_merchant(db, entity_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    raise HTTPException(
        status_code=400, detail="entity_type must be 'user' or 'merchant'"
    )


@app.get("/api/v1/models/metrics")
def model_metrics() -> dict:
    """Expose offline PyTorch MLP vs LightGBM evaluation metrics."""
    artifact = load_model_artifact()
    return {
        "model_type": artifact["model_type"],
        "trained_at": artifact["trained_at"],
        "feature_count": len(artifact["feature_names"]),
        "metrics": artifact["metrics"],
    }
