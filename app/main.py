"""FastAPI application entry point."""

from fastapi import FastAPI

app = FastAPI(title="Prompt Evaluation Service", version="0.1.0")


@app.get("/health")
def health_check() -> dict[str, str]:
    """Return service liveness status."""
    return {"status": "ok"}
