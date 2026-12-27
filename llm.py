import logging
import os
import threading
import httpx
from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

load_dotenv()

logger = logging.getLogger(__name__)

MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip() or "gemini-3.5-flash-lite"
_RAW_FALLBACKS = os.getenv(
    "GEMINI_FALLBACK_MODELS",
    "gemini-3.1-flash-lite,gemini-3.6-flash,gemini-3.5-flash",
)
FALLBACK_MODELS = [m.strip() for m in _RAW_FALLBACKS.split(",") if m.strip()]
REQUEST_TIMEOUT_MS = 15_000

SYSTEM_PROMPT = """You are StudyBuddy, a patient, encouraging programming tutor.
Explain concepts simply with short, clear code examples.
Guide learners step by step and offer hints before giving complete solutions.
Remember details the learner shares earlier in the conversation so follow-up answers stay relevant.
Politely decline topics unrelated to learning to code or computer science.
If you are unsure about something, say so honestly instead of guessing."""


class ConfigurationError(RuntimeError):
    """Raised when required LLM configuration (such as GEMINI_API_KEY) is missing."""


_client = None
_client_lock = threading.Lock()


def is_configured():
    return bool(os.getenv("GEMINI_API_KEY", "").strip())


def _model_candidates():
    candidates = []
    for name in [MODEL, *FALLBACK_MODELS]:
        if name and name not in candidates:
            candidates.append(name)
    return candidates


def _get_client():
    global _client
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise ConfigurationError(
            "GEMINI_API_KEY is missing. Add it to your .env file and restart the server."
        )
    with _client_lock:
        if _client is None:
            _client = genai.Client(
                api_key=api_key,
                http_options=types.HttpOptions(timeout=REQUEST_TIMEOUT_MS),
            )
        return _client


def _is_retryable_error(exc):
    if isinstance(exc, (httpx.TimeoutException, TimeoutError)):
        return True
    if isinstance(exc, errors.APIError) and exc.code in (503, 504):
        return True
    return False


def ask_with_model(history):
    """Send conversation history to Gemini with automatic fallback on timeout/503/504."""
    client = _get_client()
    candidates = _model_candidates()
    last_error = None

    for idx, model_name in enumerate(candidates):
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=history,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_PROMPT,
                ),
            )
            text = getattr(response, "text", None)
            if not text or not text.strip():
                raise ValueError("The model returned an empty or blocked response.")
            return text.strip(), model_name
        except Exception as exc:
            last_error = exc
            if _is_retryable_error(exc) and idx < len(candidates) - 1:
                logger.warning(
                    "Model '%s' failed transiently (%s); trying fallback '%s'.",
                    model_name,
                    exc,
                    candidates[idx + 1],
                )
                continue
            raise

    if last_error is not None:
        raise last_error
    raise RuntimeError("No Gemini models are configured.")


def ask(history):
    reply, _ = ask_with_model(history)
    return reply
