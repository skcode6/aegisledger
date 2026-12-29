from datetime import datetime, timezone
from typing import Any

from pgvector.sqlalchemy import VECTOR
from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
)
from sqlalchemy.orm import Mapped, mapped_column

from app.core.db import Base


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class User(Base):
    __tablename__ = "users"

    id: Mapped[str] = mapped_column(String(24), primary_key=True)
    full_name: Mapped[str] = mapped_column(String(120), nullable=False)
    email: Mapped[str] = mapped_column(String(160), unique=True, nullable=False)
    kyc_status: Mapped[str] = mapped_column(String(24), default="verified")
    account_age_days: Mapped[int] = mapped_column(Integer, nullable=False)
    annual_income: Mapped[float] = mapped_column(Float, nullable=False)
    credit_limit: Mapped[float] = mapped_column(Float, nullable=False)
    current_balance: Mapped[float] = mapped_column(Float, nullable=False)
    late_payments_12m: Mapped[int] = mapped_column(Integer, default=0)
    is_confirmed_fraud: Mapped[bool] = mapped_column(Boolean, default=False, index=True)
    risk_archetype: Mapped[str] = mapped_column(String(32), default="clean", index=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow
    )


class Merchant(Base):
    __tablename__ = "merchants"

    id: Mapped[str] = mapped_column(String(24), primary_key=True)
    business_name: Mapped[str] = mapped_column(String(140), nullable=False)
    mcc_category: Mapped[str] = mapped_column(String(64), nullable=False)
    account_age_days: Mapped[int] = mapped_column(Integer, nullable=False)
    monthly_gmv: Mapped[float] = mapped_column(Float, nullable=False)
    chargeback_rate: Mapped[float] = mapped_column(Float, default=0.0)
    refund_rate: Mapped[float] = mapped_column(Float, default=0.0)
    avg_fulfillment_days: Mapped[float] = mapped_column(Float, default=2.0)
    reserve_pct: Mapped[float] = mapped_column(Float, default=0.0)
    is_high_risk: Mapped[bool] = mapped_column(Boolean, default=False, index=True)
    risk_archetype: Mapped[str] = mapped_column(String(32), default="clean", index=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow
    )


class Transaction(Base):
    __tablename__ = "transactions"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    user_id: Mapped[str] = mapped_column(ForeignKey("users.id"), index=True)
    merchant_id: Mapped[str] = mapped_column(ForeignKey("merchants.id"), index=True)
    amount: Mapped[float] = mapped_column(Float, nullable=False)
    currency: Mapped[str] = mapped_column(String(8), default="USD")
    channel: Mapped[str] = mapped_column(String(24), nullable=False)
    device_id: Mapped[str] = mapped_column(String(48), index=True)
    ip_address: Mapped[str] = mapped_column(String(48), index=True)
    country: Mapped[str] = mapped_column(String(8), default="US")
    status: Mapped[str] = mapped_column(String(24), default="completed", index=True)
    is_fraud: Mapped[bool] = mapped_column(Boolean, default=False, index=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, index=True
    )


class EntityEdge(Base):
    __tablename__ = "entity_edges"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    source_id: Mapped[str] = mapped_column(String(48), index=True)
    source_type: Mapped[str] = mapped_column(String(24))
    target_id: Mapped[str] = mapped_column(String(48), index=True)
    target_type: Mapped[str] = mapped_column(String(24))
    relation: Mapped[str] = mapped_column(String(32), index=True)
    weight: Mapped[float] = mapped_column(Float, default=1.0)

    __table_args__ = (
        Index("ix_edges_src_tgt_rel", "source_id", "target_id", "relation"),
    )


class PolicyChunk(Base):
    __tablename__ = "policy_chunks"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    doc_id: Mapped[str] = mapped_column(String(64), index=True)
    title: Mapped[str] = mapped_column(String(180), nullable=False)
    section: Mapped[str] = mapped_column(String(120), nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    embedding: Mapped[Any] = mapped_column(VECTOR(768), nullable=True)


class InvestigationCase(Base):
    __tablename__ = "investigation_cases"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    entity_id: Mapped[str] = mapped_column(String(32), index=True)
    entity_type: Mapped[str] = mapped_column(String(16))
    fraud_prob: Mapped[float] = mapped_column(Float, default=0.0)
    credit_tier: Mapped[str] = mapped_column(String(8), default="C")
    seller_action: Mapped[str] = mapped_column(String(32), default="approve")
    recommended_products: Mapped[list[Any]] = mapped_column(JSON, default=list)
    agent_verdict: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    hitl_status: Mapped[str] = mapped_column(
        String(24), default="auto_resolved", index=True
    )
    analyst_notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    model_used: Mapped[str] = mapped_column(String(64), default="none")
    latency_ms: Mapped[int] = mapped_column(Integer, default=0)
    est_cost_usd: Mapped[float] = mapped_column(Float, default=0.0)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow
    )


class EvalRun(Base):
    __tablename__ = "eval_runs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    model_name: Mapped[str] = mapped_column(String(64), index=True)
    prompt_version: Mapped[str] = mapped_column(String(32), default="v1")
    total_cases: Mapped[int] = mapped_column(Integer, default=0)
    decision_accuracy: Mapped[float] = mapped_column(Float, default=0.0)
    tool_precision: Mapped[float] = mapped_column(Float, default=0.0)
    citation_faithfulness: Mapped[float] = mapped_column(Float, default=0.0)
    safety_pass_rate: Mapped[float] = mapped_column(Float, default=0.0)
    p95_latency_ms: Mapped[int] = mapped_column(Integer, default=0)
    cost_per_1k_usd: Mapped[float] = mapped_column(Float, default=0.0)
    details: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow
    )
