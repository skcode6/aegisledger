from app.main import app
from fastapi.testclient import TestClient

client = TestClient(app)


def test_mcp_tool_manifest_endpoint() -> None:
    res = client.get("/api/v1/mcp/tools")
    assert res.status_code == 200
    names = {t["name"] for t in res.json()["tools"]}
    assert {
        "score_entity_risk",
        "inspect_identity_graph",
        "retrieve_fintech_policies",
    } <= names


def test_langgraph_adjudicator_auto_closes_clean_user() -> None:
    res = client.post(
        "/api/v1/investigate",
        json={
            "entity_type": "user",
            "entity_id": "USR-0001",
            "provider": "deterministic",
        },
    )
    assert res.status_code == 200
    data = res.json()
    assert data["memo"]["recommended_action"] == "approve"
    assert data["requires_hitl"] is False
    assert data["hitl_status"] == "auto_closed"
    assert len(data["memo"]["citations"]) >= 1
    assert len(data["tool_trace"]) == 3


def test_langgraph_adjudicator_escalates_mule_and_hitl_resolves() -> None:
    inv = client.post(
        "/api/v1/investigate",
        json={
            "entity_type": "user",
            "entity_id": "USR-0183",
            "provider": "deterministic",
        },
    )
    assert inv.status_code == 200
    body = inv.json()
    assert body["memo"]["recommended_action"] == "freeze_account"
    assert body["requires_hitl"] is True
    assert body["hitl_status"] == "pending_review"
    assert "POL-FRAUD-01" in body["memo"]["citations"]

    case_id = body["case_id"]
    queue = client.get("/api/v1/cases", params={"status": "pending_review"})
    assert queue.status_code == 200
    assert any(c["case_id"] == case_id for c in queue.json()["cases"])

    resolved = client.post(
        f"/api/v1/cases/{case_id}/resolve",
        json={
            "decision": "confirm_freeze",
            "analyst_note": "Verified 2-hop shared device and bank ring; SAR filed.",
            "reviewed_by": "SIU Lead",
        },
    )
    assert resolved.status_code == 200
    assert resolved.json()["hitl_status"] == "frozen"
    assert resolved.json()["reviewed_by"] == "SIU Lead"
