import os
from typing import Optional, Type

from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_groq import ChatGroq
from langchain_xai import ChatXAI


_PLACEHOLDER_VALUES = {
    "",
    "your-api-key-here",
    "your-gemini-api-key-here",
    "your-groq-api-key-here",
    "your-xai-api-key-here",
}

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash"
DEFAULT_GEMINI_EMBEDDING_MODEL = "gemini-embedding-2-preview"
DEFAULT_GROQ_MODEL = "llama-3.1-8b-instant"
DEFAULT_GROK_MODEL = "grok-3-latest"
DEFAULT_LLM_TIMEOUT_SECONDS = 12


def _env(name: str) -> Optional[str]:
    value = os.getenv(name, "").strip()
    if value.lower() in _PLACEHOLDER_VALUES:
        return None
    return value or None


def _gemini_api_key() -> Optional[str]:
    return _env("GOOGLE_API_KEY") or _env("GEMINI_API_KEY")


def _ensure_google_api_key() -> None:
    api_key = _gemini_api_key()
    if api_key and not _env("GOOGLE_API_KEY"):
        os.environ["GOOGLE_API_KEY"] = api_key


def _gemini_chat_model(model: Optional[str], temperature: float):
    _ensure_google_api_key()
    api_key = _gemini_api_key()
    if not api_key:
        return None

    return ChatGoogleGenerativeAI(
        model=model or os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL),
        temperature=temperature,
        request_timeout=float(os.getenv("LLM_TIMEOUT_SECONDS", DEFAULT_LLM_TIMEOUT_SECONDS)),
        retries=0,
    )


def _grok_chat_model(model: Optional[str], temperature: float):
    api_key = _env("XAI_API_KEY")
    if not api_key:
        return None
    if api_key.startswith("gsk_"):
        print("Ignoring XAI_API_KEY because it looks like a Groq key, not an xAI key.")
        return None

    return ChatXAI(
        model=model or os.getenv("GROK_MODEL", DEFAULT_GROK_MODEL),
        temperature=temperature,
        timeout=float(os.getenv("LLM_TIMEOUT_SECONDS", DEFAULT_LLM_TIMEOUT_SECONDS)),
        max_retries=0,
    )


def _groq_chat_model(model: Optional[str], temperature: float):
    if not _env("GROQ_API_KEY"):
        return None

    return ChatGroq(
        model=model or os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL),
        temperature=temperature,
        timeout=float(os.getenv("LLM_TIMEOUT_SECONDS", DEFAULT_LLM_TIMEOUT_SECONDS)),
        max_retries=0,
    )


def get_chat_model(model: Optional[str] = None, temperature: float = 1):
    """Return Gemini as primary chat model, with Grok fallback when configured."""
    primary = _gemini_chat_model(model, temperature)
    groq_fallback = _groq_chat_model(None, temperature)
    grok_fallback = _grok_chat_model(None, temperature)

    fallbacks = [candidate for candidate in (groq_fallback, grok_fallback) if candidate]
    if primary and fallbacks:
        return primary.with_fallbacks(fallbacks)
    if primary:
        return primary
    if groq_fallback:
        return groq_fallback
    if grok_fallback:
        return grok_fallback

    raise RuntimeError(
        "No LLM API key configured. Set GOOGLE_API_KEY or GEMINI_API_KEY for Gemini, "
        "GROQ_API_KEY for GroqCloud, and optionally XAI_API_KEY for Grok fallback."
    )


def get_chat_model_candidates(model: Optional[str] = None, temperature: float = 1):
    """Return configured chat models in fallback order."""
    candidates = []
    primary = _gemini_chat_model(model, temperature)
    groq_fallback = _groq_chat_model(None, temperature)
    grok_fallback = _grok_chat_model(None, temperature)

    if primary:
        candidates.append(("gemini", primary))
    if groq_fallback:
        candidates.append(("groq", groq_fallback))
    if grok_fallback:
        candidates.append(("grok", grok_fallback))

    if not candidates:
        raise RuntimeError(
            "No LLM API key configured. Set GOOGLE_API_KEY or GEMINI_API_KEY for Gemini, "
            "GROQ_API_KEY for GroqCloud, and optionally XAI_API_KEY for Grok fallback."
        )

    return candidates


def get_structured_chat_model(schema: Type, model: Optional[str] = None, temperature: float = 1):
    """Return a structured Gemini model with structured Grok fallback when configured."""
    primary = _gemini_chat_model(model, temperature)
    groq_fallback = _groq_chat_model(None, temperature)
    grok_fallback = _grok_chat_model(None, temperature)

    fallbacks = [
        candidate.with_structured_output(schema)
        for candidate in (groq_fallback, grok_fallback)
        if candidate
    ]
    if primary and fallbacks:
        return primary.with_structured_output(schema).with_fallbacks(
            fallbacks
        )
    if primary:
        return primary.with_structured_output(schema)
    if groq_fallback:
        return groq_fallback.with_structured_output(schema)
    if grok_fallback:
        return grok_fallback.with_structured_output(schema)

    raise RuntimeError(
        "No LLM API key configured. Set GOOGLE_API_KEY or GEMINI_API_KEY for Gemini, "
        "GROQ_API_KEY for GroqCloud, and optionally XAI_API_KEY for Grok fallback."
    )


def get_embeddings():
    """Return Gemini embeddings for Chroma-backed RAG."""
    _ensure_google_api_key()
    if not _gemini_api_key():
        raise RuntimeError(
            "Gemini embeddings require GOOGLE_API_KEY or GEMINI_API_KEY. "
            "Grok is only used as a chat-model fallback."
        )

    return GoogleGenerativeAIEmbeddings(
        model=os.getenv("GEMINI_EMBEDDING_MODEL", DEFAULT_GEMINI_EMBEDDING_MODEL)
    )
