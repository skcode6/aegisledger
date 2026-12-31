import argparse
import hashlib
import re
from typing import Any

import numpy as np
from pgvector.sqlalchemy import Vector
from sqlalchemy import String, Text, select, text
from sqlalchemy.orm import Mapped, Session, mapped_column

from app.core.db import SessionLocal
from app.core.models import Base
from app.rag.policy_corpus import POLICY_DOCUMENTS

EMBEDDING_DIM = 256
TOKEN_RE = re.compile(r"[a-z0-9.%_-]+")


class RiskPolicyChunk(Base):
    __tablename__ = "risk_policy_chunks"

    policy_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    domain: Mapped[str] = mapped_column(String(32), index=True)
    title: Mapped[str] = mapped_column(String(200))
    severity: Mapped[str] = mapped_column(String(24))
    content: Mapped[str] = mapped_column(Text)
    embedding: Mapped[list[float]] = mapped_column(Vector(EMBEDDING_DIM))


def _extract_tokens(raw_text: str) -> list[str]:
    return [t for t in TOKEN_RE.findall(raw_text.lower()) if len(t) >= 2]


def embed_text(raw_text: str, dim: int = EMBEDDING_DIM) -> list[float]:
    """Deterministic 256-dim signed hashed unigram + char-3gram embedding (zero RAM bloat)."""
    vec = np.zeros(dim, dtype=np.float32)
    tokens = _extract_tokens(raw_text)

    features: list[tuple[str, float]] = []
    for tok in tokens:
        features.append((f"w:{tok}", 2.0))
        if len(tok) >= 4:
            padded = f"<{tok}>"
            for i in range(len(padded) - 2):
                features.append((f"g:{padded[i : i + 3]}", 0.6))

    for idx in range(len(tokens) - 1):
        features.append((f"b:{tokens[idx]}_{tokens[idx + 1]}", 1.5))

    for feat, weight in features:
        digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
        bucket = int.from_bytes(digest[:4], "little") % dim
        sign = 1.0 if (digest[4] & 1) == 0 else -1.0
        vec[bucket] += sign * weight

    norm = float(np.linalg.norm(vec))
    if norm < 1e-8:
        vec[0] = 1.0
        return vec.tolist()
    return (vec / norm).tolist()


def ensure_policy_table(db: Session) -> None:
    db.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
    db.commit()
    RiskPolicyChunk.__table__.create(bind=db.get_bind(), checkfirst=True)


def seed_policies(db: Session) -> int:
    """Upsert all fintech policy clauses and their 256-dim vectors into Neon pgvector."""
    ensure_policy_table(db)

    for doc in POLICY_DOCUMENTS:
        full_text = (
            f"{doc['policy_id']} {doc['domain']} {doc['title']} {doc['content']}"
        )
        vec = embed_text(full_text)
        existing = db.get(RiskPolicyChunk, doc["policy_id"])
        if existing is None:
            db.add(
                RiskPolicyChunk(
                    policy_id=doc["policy_id"],
                    domain=doc["domain"],
                    title=doc["title"],
                    severity=doc["severity"],
                    content=doc["content"],
                    embedding=vec,
                )
            )
        else:
            existing.domain = doc["domain"]
            existing.title = doc["title"]
            existing.severity = doc["severity"]
            existing.content = doc["content"]
            existing.embedding = vec

    db.commit()
    return len(POLICY_DOCUMENTS)


def search_policies(
    db: Session,
    query: str,
    top_k: int = 4,
    domain: str | None = None,
) -> list[dict[str, Any]]:
    """Hybrid retrieval combining Neon pgvector cosine similarity and lexical overlap."""
    q_vec = embed_text(query)
    q_tokens = set(_extract_tokens(query))

    distance_expr = RiskPolicyChunk.embedding.cosine_distance(q_vec).label("distance")
    stmt = select(RiskPolicyChunk, distance_expr)
    if domain and domain.lower() != "all":
        stmt = stmt.where(RiskPolicyChunk.domain == domain.lower().strip())
    stmt = stmt.order_by(distance_expr).limit(max(top_k * 3, 10))

    rows = db.execute(stmt).all()
    if not rows:
        # Auto-seed once if the table exists but is empty
        seed_policies(db)
        rows = db.execute(stmt).all()

    scored: list[dict[str, Any]] = []
    for chunk, dist in rows:
        vec_sim = max(0.0, min(1.0, 1.0 - float(dist)))
        doc_tokens = set(
            _extract_tokens(f"{chunk.policy_id} {chunk.title} {chunk.content}")
        )
        overlap = len(q_tokens & doc_tokens) / max(len(q_tokens), 1)
        hybrid = round(0.60 * vec_sim + 0.40 * overlap, 4)

        scored.append(
            {
                "policy_id": chunk.policy_id,
                "domain": chunk.domain,
                "title": chunk.title,
                "severity": chunk.severity,
                "content": chunk.content,
                "vector_similarity": round(vec_sim, 4),
                "lexical_overlap": round(overlap, 4),
                "hybrid_score": hybrid,
            }
        )

    scored.sort(key=lambda item: item["hybrid_score"], reverse=True)
    return scored[:top_k]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Seed or query AegisLedger pgvector policies."
    )
    parser.add_argument(
        "--seed", action="store_true", help="Upsert policy corpus into Neon"
    )
    parser.add_argument(
        "--query", type=str, default="", help="Test hybrid policy search"
    )
    args = parser.parse_args()

    db = SessionLocal()
    try:
        if args.seed:
            count = seed_policies(db)
            print(
                f"Seeded {count} fintech policy clauses into Neon pgvector (risk_policy_chunks)."
            )
        if args.query:
            hits = search_policies(db, args.query, top_k=3)
            for idx, h in enumerate(hits, start=1):
                print(
                    f"{idx}. [{h['policy_id']}] {h['title']} "
                    f"(hybrid={h['hybrid_score']}, vec={h['vector_similarity']})"
                )
    finally:
        db.close()


if __name__ == "__main__":
    main()
