import time

from fastapi import Depends, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sqlalchemy import func, select, text
from sqlalchemy.orm import Session

from app.agents.adjudicator import list_cases, resolve_hitl_case, run_investigation
from app.core.config import settings
from app.core.db import get_db
from app.core.models import EntityEdge, Merchant, Transaction, User
from app.evals.run_eval import load_eval_report, run_full_evaluation
from app.mcp_tools.risk_tools import MCP_TOOL_MANIFEST
from app.ml.scorer import load_model_artifact, score_merchant, score_user
from app.rag.retriever import search_policies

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


@app.get("/api/v1/policies/search")
def query_policies(
    q: str,
    top_k: int = 4,
    domain: str | None = None,
    db: Session = Depends(get_db),
) -> dict:
    """Hybrid pgvector + lexical search over AegisLedger underwriting & fraud policies."""
    if not q.strip():
        raise HTTPException(
            status_code=400, detail="Query parameter 'q' cannot be empty"
        )
    results = search_policies(db, query=q, top_k=max(1, min(top_k, 10)), domain=domain)
    return {"query": q, "count": len(results), "results": results}


class InvestigateRequest(BaseModel):
    entity_type: str
    entity_id: str
    provider: str = "auto"


class ResolveCaseRequest(BaseModel):
    decision: str
    analyst_note: str
    reviewed_by: str = "Lead Risk Analyst"


@app.get("/api/v1/mcp/tools")
def get_mcp_tools() -> dict:
    """Expose MCP-compatible tool manifest for agentic orchestration."""
    return {"protocol": "mcp-tool-manifest-v1", "tools": MCP_TOOL_MANIFEST}


@app.post("/api/v1/investigate")
def investigate_entity(
    payload: InvestigateRequest,
    db: Session = Depends(get_db),
) -> dict:
    """Run the LangGraph multi-agent adjudicator with MCP tools and pgvector citations."""
    et = payload.entity_type.lower().strip()
    if et not in ("user", "merchant"):
        raise HTTPException(
            status_code=400, detail="entity_type must be 'user' or 'merchant'"
        )
    try:
        return run_investigation(
            db,
            entity_type=et,
            entity_id=payload.entity_id,
            provider=payload.provider,
        )
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/v1/cases")
def get_risk_cases(
    status: str | None = None,
    limit: int = 30,
    db: Session = Depends(get_db),
) -> dict:
    """List persisted investigation and HITL Review Queue cases."""
    cases = list_cases(db, status=status, limit=max(1, min(limit, 100)))
    return {"count": len(cases), "cases": cases}


@app.post("/api/v1/cases/{case_id}/resolve")
def resolve_case(
    case_id: str,
    payload: ResolveCaseRequest,
    db: Session = Depends(get_db),
) -> dict:
    """Record human-in-the-loop analyst sign-off and audit rationale."""
    try:
        return resolve_hitl_case(
            db,
            case_id=case_id,
            decision=payload.decision,
            analyst_note=payload.analyst_note,
            reviewed_by=payload.reviewed_by,
        )
    except ValueError as exc:
        code = 404 if "not found" in str(exc).lower() else 400
        raise HTTPException(status_code=code, detail=str(exc)) from exc


@app.get("/api/v1/evals/summary")
def get_eval_summary() -> dict:
    """Return the latest 50-scenario benchmark report, HF artifact telemetry, and model trade-offs."""
    return load_eval_report()


@app.post("/api/v1/evals/run")
def trigger_eval_run(live_llms: bool = False) -> dict:
    """Re-run the 50-scenario risk, RAG, and adversarial guardrail benchmark."""
    return run_full_evaluation(include_live_llms=live_llms)
