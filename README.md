# Prompt Evaluation Service

Minimal FastAPI service for evaluating LLM prompt-response pairs against custom rubric criteria using **Groq** or **Gemini**.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
```

Set `GROQ_API_KEY` or `GEMINI_API_KEY` and `DEFAULT_PROVIDER` in `.env`.

## Run

```bash
uvicorn app.main:app --reload
```

- `GET /health` — liveness check
- `POST /evaluate` — evaluate a `prompt` and `response` against `criteria` using `groq` or `gemini`

## Test

```bash
pytest -v
```
