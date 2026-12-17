import pytest
from fastapi.testclient import TestClient
from src.main import app

client = TestClient(app)


def test_health_endpoint():
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json()["status"] == "ok"


@pytest.mark.integration
def test_structured_grounding_gate():
    payload = {
        "prompt": "Context: Lease #TR-904 expires on 2028-06-30 with a 3% escalation cap. Question: What is the escalation cap?",
        "system_prompt": "Answer strictly from the provided context. Include the exact percentage.",
    }
    res = client.post("/v1/query", json=payload)
    assert res.status_code == 200
    data = res.json()
    assert "3%" in data["answer"]
    assert data["latency_ms"] < 10000