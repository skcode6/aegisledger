from app.main import app
from fastapi.testclient import TestClient

client = TestClient(app)


def test_health_endpoint() -> None:
    response = client.get("/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["service"] == "AegisLedger"
    assert payload["counts"]["users"] >= 200
    assert payload["counts"]["graph_edges"] > 0


def test_sample_entities_endpoint() -> None:
    response = client.get("/api/v1/entities/sample")
    assert response.status_code == 200
    payload = response.json()
    assert len(payload["users"]) >= 10
    assert len(payload["merchants"]) >= 10
