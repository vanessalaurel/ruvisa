"""LLM configuration for the skincare agent.

Provider is chosen by RUVISA_LLM_PROVIDER (ollama | groq | gemini). If unset, the first
provider whose API key is present wins (Groq, then Gemini), otherwise local Ollama.

Free options (as of late 2026):
  ollama  qwen3:8b            local, unlimited; best free tool-calling model that fits a laptop
  groq    openai/gpt-oss-120b hosted free tier (~30 req/min, 1K req/day, 8K tokens/min)
  gemini  gemini-3.8-flash    hosted free tier (small daily quota per project)
"""

import logging
import os

logger = logging.getLogger(__name__)

DEFAULT_MODELS = {
    "ollama": "qwen3:8b",
    "groq": "openai/gpt-oss-120b",
    "gemini": "gemini-3.8-flash",
}
DEFAULT_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")


def get_provider() -> str:
    explicit = os.environ.get("RUVISA_LLM_PROVIDER", "").lower()
    if explicit in DEFAULT_MODELS:
        return explicit
    if os.environ.get("GROQ_API_KEY"):
        return "groq"
    if os.environ.get("GOOGLE_API_KEY"):
        return "gemini"
    return "ollama"


def get_default_model(provider: str | None = None) -> str:
    return os.environ.get("SKINCARE_LLM_MODEL") or DEFAULT_MODELS[provider or get_provider()]


# Backwards-compatible names used by tests/scripts.
DEFAULT_MODEL = get_default_model()


def _flag(name: str, default: str) -> bool:
    return os.environ.get(name, default).lower() not in ("0", "false", "no")


def get_llm(model: str | None = None, temperature: float = 0.3):
    provider = get_provider()
    model = model or get_default_model(provider)
    logger.info("LLM provider=%s model=%s", provider, model)

    if provider == "groq":
        from langchain_groq import ChatGroq

        return ChatGroq(model=model, temperature=temperature)

    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(model=model, temperature=temperature)

    from langchain_ollama import ChatOllama

    return ChatOllama(
        model=model,
        base_url=DEFAULT_BASE_URL,
        temperature=temperature,
        # Qwen3 "thinks" before every tool call by default; off = faster, more reliable tools.
        reasoning=_flag("RUVISA_LLM_REASONING", "0"),
        # Tool schemas + user context + search results need more than Ollama's 2K default.
        num_ctx=int(os.environ.get("RUVISA_LLM_NUM_CTX", "16384")),
    )
