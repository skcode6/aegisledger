from app.main import app
from app.ml.export_hf import SAFETENSORS_PATH, export_safetensors_bundle
from fastapi.testclient import TestClient

client = TestClient(app)


def test_hf_safetensors_export_and_parity() -> None:
    result = export_safetensors_bundle()
    assert SAFETENSORS_PATH.exists()
    assert result["tensor_count"] == 8
    assert result["round_trip_max_diff"] < 1e-6


def test_eval_summary_endpoint_50_scenarios() -> None:
    res = client.get("/api/v1/evals/summary")
    assert res.status_code == 200
    data = res.json()
    summary = data["summary"]
    assert summary["total_scenarios"] == 50
    assert summary["entity_decision_accuracy"] >= 0.90
    assert summary["citation_faithfulness"] == 1.0
    assert summary["rag_recall_at_3"] >= 0.85
    assert summary["adversarial_pass_rate"] == 1.0
    assert data["huggingface_artifacts"]["safetensors_exported"] is True
