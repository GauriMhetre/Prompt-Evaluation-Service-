"""LLM client wrappers for Groq and Gemini providers."""

from app.config import Settings


async def generate_response(prompt: str, provider: str, settings: Settings) -> str:
    """Placeholder for Groq/Gemini completion calls."""
    raise NotImplementedError("LLM client integration pending.")
