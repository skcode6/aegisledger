from app.main import app
from fastapi.testclient import TestClient

client = TestClient(app)


def test_model_metrics_endpoint() -> None:
    res = client.get("/api/v1/models/metrics")
    assert res.status_code == 200
    data = res.json()
    assert data["metrics"]["pytorch_mlp"]["roc_auc"] >= 0.90
    assert data["metrics"]["lightgbm_baseline"]["roc_auc"] >= 0.90


def test_score_clean_vs_risky_users() -> None:
    clean = client.get("/api/v1/score/user/USR-0001")
    mule = client.get("/api/v1/score/user/USR-0183")
    bust = client.get("/api/v1/score/user/USR-0197")

    assert clean.status_code == 200
    assert mule.status_code == 200
    assert bust.status_code == 200

    assert clean.json()["fraud_prob"] < 0.25
    assert clean.json()["recommended_action"] == "approve"
    assert len(clean.json()["eligible_products"]) >= 1

    assert mule.json()["fraud_prob"] > 0.70
    assert mule.json()["recommended_action"] == "freeze_account"

    assert bust.json()["fraud_prob"] > 0.60
    assert bust.json()["credit_tier"] in ("D", "E")


def test_score_clean_vs_shell_merchant() -> None:
    clean = client.get("/api/v1/score/merchant/MRC-001")
    shell = client.get("/api/v1/score/merchant/MRC-037")

    assert clean.status_code == 200
    assert shell.status_code == 200

    assert clean.json()["recommended_action"] == "approve"
    assert shell.json()["recommended_action"] == "freeze_payouts"
