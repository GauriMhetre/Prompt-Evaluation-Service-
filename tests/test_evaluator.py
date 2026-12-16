"""Unit tests for prompt building, JSON parsing, and evaluation orchestration."""

import json
import pytest
from app.config import Settings
from app.evaluator import build_judge_prompt, evaluate_prompt, parse_judge_output
from app.schemas import EvaluationRequest


def test_build_judge_prompt_includes_criteria() -> None:
    req = EvaluationRequest(prompt="Explain gravity", response="It pulls mass together.", criteria=["clarity", "accuracy"])
    prompt = build_judge_prompt(req)
    assert "clarity, accuracy" in prompt
    assert "Explain gravity" in prompt
    assert "It pulls mass together." in prompt


def test_parse_judge_output_strips_markdown_fences() -> None:
    raw = '```json\n{"criteria_scores": [{"criterion": "clarity", "score": 8.5, "reason": "Clear."}], "summary": "Good."}\n```'
    scores, summary = parse_judge_output(raw)
    assert len(scores) == 1
    assert scores[0].score == 8.5
    assert summary == "Good."


def test_parse_judge_output_invalid_json_raises() -> None:
    with pytest.raises(ValueError, match="Invalid evaluator JSON output"):
        parse_judge_output("not json")


@pytest.mark.anyio
async def test_evaluate_prompt_computes_average(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_json = json.dumps({
        "criteria_scores": [
            {"criterion": "clarity", "score": 8.0, "reason": "Clear"},
            {"criterion": "relevance", "score": 10.0, "reason": "On topic"},
        ],
        "summary": "Strong answer.",
    })

    async def fake_groq(prompt: str, settings: Settings) -> tuple[str, str]:
        return fake_json, "llama-3.1-8b-instant"

    monkeypatch.setitem(__import__("app.evaluator", fromlist=["PROVIDERS"]).PROVIDERS, "groq", fake_groq)
    req = EvaluationRequest(prompt="Hi", response="Hello there!", criteria=["clarity", "relevance"])
    result = await evaluate_prompt(req, Settings(default_provider="groq"))

    assert result.provider == "groq"
    assert result.overall_score == 9.0
    assert result.summary == "Strong answer."
