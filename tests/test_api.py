"""API endpoint tests using FastAPI TestClient and mocked LLM providers."""

import json
import pytest
from fastapi.testclient import TestClient
from app.config import Settings, get_settings
from app.main import app
from app.providers import PROVIDERS

client = TestClient(app)


def test_health_endpoint() -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_evaluate_endpoint_success(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_payload = json.dumps({
        "criteria_scores": [{"criterion": "clarity", "score": 9.0, "reason": "Concise."}],
        "summary": "Well structured.",
    })

    async def fake_gemini(prompt: str, settings: Settings) -> tuple[str, str]:
        return fake_payload, "gemini-2.0-flash"

    monkeypatch.setitem(PROVIDERS, "gemini", fake_gemini)
    app.dependency_overrides[get_settings] = lambda: Settings(default_provider="gemini")

    try:
        resp = client.post("/evaluate", json={"prompt": "Define API", "response": "An interface.", "provider": "gemini"})
        assert resp.status_code == 200
        body = resp.json()
        assert body["provider"] == "gemini"
        assert body["overall_score"] == 9.0
    finally:
        app.dependency_overrides.clear()


def test_evaluate_endpoint_missing_api_key_returns_400() -> None:
    app.dependency_overrides[get_settings] = lambda: Settings(default_provider="groq", groq_api_key="")
    try:
        resp = client.post("/evaluate", json={"prompt": "Hi", "response": "Hello"})
        assert resp.status_code == 400
        assert "GROQ_API_KEY" in resp.json()["detail"]
    finally:
        app.dependency_overrides.clear()
