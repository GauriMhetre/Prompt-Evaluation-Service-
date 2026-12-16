"""Core prompt evaluation logic: prompt construction, LLM call, and JSON parsing."""

import json
from app.config import Settings
from app.providers import PROVIDERS
from app.schemas import CriterionScore, EvaluationRequest, EvaluationResponse


def build_judge_prompt(request: EvaluationRequest) -> str:
    """Format the evaluation rubric and target prompt/response into a JSON-only instruction."""
    criteria_list = ", ".join(request.criteria)
    return (
        "You are an objective LLM response evaluator.\n"
        f"Score the response on each criterion from 0 to 10: {criteria_list}.\n"
        "Return ONLY valid JSON with this exact schema:\n"
        '{"criteria_scores": [{"criterion": str, "score": float, "reason": str}], "summary": str}\n\n'
        f"Prompt:\n{request.prompt}\n\n"
        f"Response:\n{request.response}"
    )


def parse_judge_output(raw_text: str) -> tuple[list[CriterionScore], str]:
    """Parse raw JSON (with optional markdown fences) into CriterionScore items and summary."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        cleaned = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:]).strip()

    try:
        payload = json.loads(cleaned)
        scores = [CriterionScore(**item) for item in payload["criteria_scores"]]
        summary = str(payload["summary"])
    except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid evaluator JSON output: {exc}") from exc

    if not scores:
        raise ValueError("Evaluator returned no criterion scores.")
    return scores, summary


async def evaluate_prompt(request: EvaluationRequest, settings: Settings) -> EvaluationResponse:
    """Run prompt evaluation against the selected provider and return structured scores."""
    provider_name = request.provider or settings.default_provider
    provider_fn = PROVIDERS.get(provider_name)
    if provider_fn is None:
        raise ValueError(f"Unsupported provider: {provider_name}")

    judge_prompt = build_judge_prompt(request)
    raw_text, model_name = await provider_fn(judge_prompt, settings)
    scores, summary = parse_judge_output(raw_text)
    overall = round(sum(item.score for item in scores) / len(scores), 2)

    return EvaluationResponse(
        provider=provider_name,
        model=model_name,
        overall_score=overall,
        criteria_scores=scores,
        summary=summary,
    )
