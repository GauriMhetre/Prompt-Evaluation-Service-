"""FastAPI application exposing health and prompt evaluation endpoints."""

import httpx
from fastapi import Depends, FastAPI, HTTPException
from app.config import Settings, get_settings
from app.evaluator import evaluate_prompt
from app.schemas import EvaluationRequest, EvaluationResponse

app = FastAPI(title="Prompt Evaluation Service", version="0.1.0")


@app.get("/health")
def health_check() -> dict[str, str]:
    """Return service liveness status."""
    return {"status": "ok"}


@app.post("/evaluate", response_model=EvaluationResponse)
async def evaluate(
    request: EvaluationRequest,
    settings: Settings = Depends(get_settings),
) -> EvaluationResponse:
    """Evaluate a prompt-response pair using the configured Groq or Gemini provider."""
    try:
        return await evaluate_prompt(request, settings)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=502, detail=f"Upstream LLM request failed: {exc}") from exc
