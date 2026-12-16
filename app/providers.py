"""Lightweight async HTTP clients for Groq and Gemini LLM APIs."""

import httpx
from app.config import Settings

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
GEMINI_URL_TEMPLATE = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"


async def call_groq(prompt: str, settings: Settings) -> tuple[str, str]:
    """Send an evaluation prompt to Groq and return (raw_text, model_name)."""
    if not settings.groq_api_key:
        raise ValueError("GROQ_API_KEY is not configured.")

    headers = {"Authorization": f"Bearer {settings.groq_api_key}"}
    payload = {
        "model": settings.groq_model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "response_format": {"type": "json_object"},
    }

    async with httpx.AsyncClient(timeout=30.0) as client:
        resp = await client.post(GROQ_URL, headers=headers, json=payload)
        resp.raise_for_status()
        data = resp.json()

    text = data["choices"][0]["message"]["content"]
    return text, settings.groq_model


async def call_gemini(prompt: str, settings: Settings) -> tuple[str, str]:
    """Send an evaluation prompt to Gemini and return (raw_text, model_name)."""
    if not settings.gemini_api_key:
        raise ValueError("GEMINI_API_KEY is not configured.")

    url = GEMINI_URL_TEMPLATE.format(model=settings.gemini_model)
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0.0,
            "responseMimeType": "application/json",
        },
    }

    async with httpx.AsyncClient(timeout=30.0) as client:
        resp = await client.post(url, params={"key": settings.gemini_api_key}, json=payload)
        resp.raise_for_status()
        data = resp.json()

    text = data["candidates"][0]["content"]["parts"][0]["text"]
    return text, settings.gemini_model


PROVIDERS = {
    "groq": call_groq,
    "gemini": call_gemini,
}
