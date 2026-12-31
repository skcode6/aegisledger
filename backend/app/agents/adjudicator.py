import json
import time
import uuid
from datetime import datetime, timezone
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph
from sqlalchemy import Boolean, DateTime, Float, String, Text, desc, select
from sqlalchemy.orm import Mapped, Session, mapped_column

from app.agents.llm_client import synthesize_adjudication
from app.core.models import Base
from app.mcp_tools.risk_tools import execute_mcp_tool


class RiskCase(Base):
    __tablename__ = "risk_cases"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    entity_id: Mapped[str] = mapped_column(String(32), index=True)
    entity_type: Mapped[str] = mapped_column(String(16))
    entity_name: Mapped[str] = mapped_column(String(120))
    risk_score: Mapped[float] = mapped_column(Float)
    recommended_action: Mapped[str] = mapped_column(String(32))
    final_action: Mapped[str | None] = mapped_column(String(32), nullable=True)
    requires_hitl: Mapped[bool] = mapped_column(Boolean, default=False)
    hitl_status: Mapped[str] = mapped_column(String(24), index=True)
    provider_used: Mapped[str] = mapped_column(String(32))
    model_used: Mapped[str] = mapped_column(String(64))
    total_latency_ms: Mapped[float] = mapped_column(Float)
    citations_json: Mapped[str] = mapped_column(Text)
    memo_json: Mapped[str] = mapped_column(Text)
    tool_trace_json: Mapped[str] = mapped_column(Text)
    analyst_note: Mapped[str | None] = mapped_column(Text, nullable=True)
    reviewed_by: Mapped[str | None] = mapped_column(String(80), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc)
    )
    reviewed_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )


class InvestigationState(TypedDict, total=False):
    entity_type: str
    entity_id: str
    provider: str
    score_data: dict[str, Any]
    graph_data: dict[str, Any]
    policies: list[dict[str, Any]]
    tool_trace: list[dict[str, Any]]
    memo: dict[str, Any]
    provider_used: str
    model_used: str
    llm_latency_ms: float
    fallback_reason: str | None
    requires_hitl: bool
    hitl_status: str
    case_id: str
    started_perf: float
    total_latency_ms: float


def ensure_cases_table(db: Session) -> None:
    RiskCase.__table__.create(bind=db.get_bind(), checkfirst=True)


def _serialize_case(case: RiskCase) -> dict[str, Any]:
    return {
        "case_id": case.id,
        "entity_id": case.entity_id,
        "entity_type": case.entity_type,
        "entity_name": case.entity_name,
        "risk_score": case.risk_score,
        "recommended_action": case.recommended_action,
        "final_action": case.final_action,
        "requires_hitl": case.requires_hitl,
        "hitl_status": case.hitl_status,
        "provider_used": case.provider_used,
        "model_used": case.model_used,
        "total_latency_ms": case.total_latency_ms,
        "citations": json.loads(case.citations_json),
        "memo": json.loads(case.memo_json),
        "tool_trace": json.loads(case.tool_trace_json),
        "analyst_note": case.analyst_note,
        "reviewed_by": case.reviewed_by,
        "created_at": case.created_at.isoformat() if case.created_at else None,
        "reviewed_at": case.reviewed_at.isoformat() if case.reviewed_at else None,
    }


def _build_policy_query(score_data: dict[str, Any]) -> str:
    parts = [score_data["entity_type"], score_data["recommended_action"]]
    if score_data["graph"]["fraud_ring_flag"]:
        parts.append("2-hop confirmed fraud ring shared device bank freeze")
    for d in score_data.get("risk_drivers", [])[:3]:
        parts.append(d["label"])
    if score_data["recommended_action"] == "approve":
        parts.append("credit tier product eligibility auto-approve")
    elif score_data["recommended_action"] in ("manual_review", "rolling_reserve_15pct"):
        parts.append("HITL escalation analyst review rolling reserve chargeback")
    return " ".join(parts)


def run_investigation(
    db: Session,
    entity_type: str,
    entity_id: str,
    provider: str = "auto",
) -> dict[str, Any]:
    """Execute the 4-node LangGraph multi-agent risk investigation and persist the audit case."""
    ensure_cases_table(db)

    def quant_agent_node(state: InvestigationState) -> InvestigationState:
        score_res, trace1 = execute_mcp_tool(
            db,
            "score_entity_risk",
            {"entity_type": state["entity_type"], "entity_id": state["entity_id"]},
        )
        graph_res, trace2 = execute_mcp_tool(
            db,
            "inspect_identity_graph",
            {"entity_id": state["entity_id"], "max_hops": 2},
        )
        return {
            "score_data": score_res,
            "graph_data": graph_res,
            "tool_trace": [trace1, trace2],
        }

    def policy_agent_node(state: InvestigationState) -> InvestigationState:
        query = _build_policy_query(state["score_data"])
        policies, trace = execute_mcp_tool(
            db,
            "retrieve_fintech_policies",
            {"query": query, "top_k": 4},
        )
        return {
            "policies": policies,
            "tool_trace": [*state.get("tool_trace", []), trace],
        }

    def adjudicator_agent_node(state: InvestigationState) -> InvestigationState:
        synth = synthesize_adjudication(
            score_data=state["score_data"],
            policies=state["policies"],
            provider=state.get("provider", "auto"),
        )
        action = synth["memo"]["recommended_action"]
        requires_hitl = action != "approve"
        return {
            "memo": synth["memo"],
            "provider_used": synth["provider_used"],
            "model_used": synth["model_used"],
            "llm_latency_ms": synth["llm_latency_ms"],
            "fallback_reason": synth["fallback_reason"],
            "requires_hitl": requires_hitl,
            "hitl_status": "pending_review" if requires_hitl else "auto_closed",
        }

    def route_after_adjudication(state: InvestigationState) -> str:
        return "escalate_hitl" if state.get("requires_hitl") else "auto_close"

    def persist_case_node(state: InvestigationState) -> InvestigationState:
        score = state["score_data"]
        prob = float(score.get("fraud_prob", score.get("seller_risk_prob", 0.0)))
        total_ms = round((time.perf_counter() - state["started_perf"]) * 1000.0, 2)
        case_id = f"CASE-{uuid.uuid4().hex[:8].upper()}"

        record = RiskCase(
            id=case_id,
            entity_id=score["entity_id"],
            entity_type=score["entity_type"],
            entity_name=score["name"],
            risk_score=prob,
            recommended_action=state["memo"]["recommended_action"],
            final_action=None
            if state["requires_hitl"]
            else state["memo"]["recommended_action"],
            requires_hitl=state["requires_hitl"],
            hitl_status=state["hitl_status"],
            provider_used=state["provider_used"],
            model_used=state["model_used"],
            total_latency_ms=total_ms,
            citations_json=json.dumps(state["memo"]["citations"]),
            memo_json=json.dumps(state["memo"]),
            tool_trace_json=json.dumps(state["tool_trace"]),
        )
        db.add(record)
        db.commit()
        return {"case_id": case_id, "total_latency_ms": total_ms}

    workflow = StateGraph(InvestigationState)
    workflow.add_node("quant_agent", quant_agent_node)
    workflow.add_node("policy_agent", policy_agent_node)
    workflow.add_node("adjudicator_agent", adjudicator_agent_node)
    workflow.add_node("escalate_hitl", persist_case_node)
    workflow.add_node("auto_close", persist_case_node)

    workflow.add_edge(START, "quant_agent")
    workflow.add_edge("quant_agent", "policy_agent")
    workflow.add_edge("policy_agent", "adjudicator_agent")
    workflow.add_conditional_edges(
        "adjudicator_agent",
        route_after_adjudication,
        {"escalate_hitl": "escalate_hitl", "auto_close": "auto_close"},
    )
    workflow.add_edge("escalate_hitl", END)
    workflow.add_edge("auto_close", END)

    app_graph = workflow.compile()
    final_state = app_graph.invoke(
        {
            "entity_type": entity_type.lower().strip(),
            "entity_id": entity_id.strip(),
            "provider": provider,
            "started_perf": time.perf_counter(),
        }
    )

    return {
        "case_id": final_state["case_id"],
        "entity_id": final_state["score_data"]["entity_id"],
        "entity_type": final_state["score_data"]["entity_type"],
        "entity_name": final_state["score_data"]["name"],
        "requires_hitl": final_state["requires_hitl"],
        "hitl_status": final_state["hitl_status"],
        "provider_used": final_state["provider_used"],
        "model_used": final_state["model_used"],
        "llm_latency_ms": final_state["llm_latency_ms"],
        "total_latency_ms": final_state["total_latency_ms"],
        "fallback_reason": final_state["fallback_reason"],
        "memo": final_state["memo"],
        "retrieved_policies": final_state["policies"],
        "tool_trace": final_state["tool_trace"],
        "score": final_state["score_data"],
    }


def list_cases(
    db: Session, status: str | None = None, limit: int = 30
) -> list[dict[str, Any]]:
    ensure_cases_table(db)
    stmt = select(RiskCase).order_by(desc(RiskCase.created_at)).limit(limit)
    if status and status != "all":
        stmt = stmt.where(RiskCase.hitl_status == status)
    rows = db.scalars(stmt).all()
    return [_serialize_case(r) for r in rows]


def resolve_hitl_case(
    db: Session,
    case_id: str,
    decision: str,
    analyst_note: str,
    reviewed_by: str = "Risk Analyst",
) -> dict[str, Any]:
    ensure_cases_table(db)
    record = db.get(RiskCase, case_id)
    if record is None:
        raise ValueError(f"Case not found: {case_id}")

    decision_clean = decision.lower().strip()
    status_map = {
        "approve": "approved",
        "override_approve": "overridden",
        "confirm_freeze": "frozen",
        "confirm_reserve": "approved",
    }
    if decision_clean not in status_map:
        raise ValueError(
            "decision must be one of: approve, override_approve, confirm_freeze, confirm_reserve"
        )

    record.hitl_status = status_map[decision_clean]
    record.final_action = (
        "approve"
        if decision_clean in ("approve", "override_approve")
        else record.recommended_action
    )
    record.analyst_note = analyst_note.strip()
    record.reviewed_by = reviewed_by.strip() or "Risk Analyst"
    record.reviewed_at = datetime.now(timezone.utc)
    db.commit()
    db.refresh(record)
    return _serialize_case(record)
