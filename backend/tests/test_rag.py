from app.core.db import SessionLocal
from app.main import app
from app.rag.retriever import search_policies, seed_policies
from fastapi.testclient import TestClient

client = TestClient(app)


def test_policy_seed_and_fraud_ring_retrieval() -> None:
    db = SessionLocal()
    try:
        count = seed_policies(db)
        assert count == 10

        hits = search_policies(
            db, "2-hop confirmed fraud shared device bank mule ring freeze", top_k=3
        )
        ids = [h["policy_id"] for h in hits]
        assert "POL-FRAUD-01" in ids[:2]
        assert hits[0]["hybrid_score"] > 0.25
    finally:
        db.close()


def test_merchant_chargeback_policy_retrieval() -> None:
    db = SessionLocal()
    try:
        hits = search_policies(
            db,
            "merchant chargeback rate exceeds 1.5% rolling reserve settlement",
            top_k=3,
        )
        assert hits[0]["policy_id"] == "POL-MERCH-01"
    finally:
        db.close()


def test_policies_search_api_endpoint() -> None:
    res = client.get(
        "/api/v1/policies/search",
        params={"q": "borderline manual review HITL analyst escalation", "top_k": 3},
    )
    assert res.status_code == 200
    payload = res.json()
    assert payload["count"] == 3
    assert any(item["policy_id"] == "POL-HITL-01" for item in payload["results"])
