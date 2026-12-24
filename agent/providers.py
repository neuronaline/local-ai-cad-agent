"""The LLM providers: their names, API keys, key pages and reasoning effort levels."""
from __future__ import annotations

from dataclasses import dataclass

EFFORT_LEVELS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")
# What every Gemini model accepts; reasoning_efforts() adds the levels of single models.
_GEMINI_EFFORTS = ("none", "low", "medium", "high")


@dataclass(frozen=True)
class Provider:
    slug: str
    label: str
    key_env: str = ""
    key_url: str = ""
    aliases: tuple[str, ...] = ()
    efforts: tuple[str, ...] = EFFORT_LEVELS
    # The name in error messages, where it says more than ``label``.
    error_label: str = ""


PROVIDERS = (
    Provider("openrouter", "OpenRouter", "OPENROUTER_API_KEY", "https://openrouter.ai/keys"),
    Provider("openai", "OpenAI", "OPENAI_API_KEY", "https://platform.openai.com/api-keys"),
    Provider("ollama", "Ollama", "OLLAMA_API_KEY"),
    Provider(
        "gemini",
        "Google AI Studio",
        "GEMINI_API_KEY",  # or GOOGLE_API_KEY, see llm_base.api_key_env()
        "https://aistudio.google.com/apikey",
        aliases=("google", "aistudio", "google_ai_studio", "google-ai-studio", "ai_studio"),
        efforts=_GEMINI_EFFORTS,
    ),
    Provider(
        "vertex",
        "Google Cloud Vertex AI",
        aliases=("gcloud",),
        efforts=_GEMINI_EFFORTS,
        error_label="Google Cloud Vertex AI (gcloud)",
    ),
    Provider(
        "mimo",
        "Xiaomi MiMo",
        "MIMO_API_KEY",
        "https://platform.xiaomimimo.com",
        aliases=("xiaomi", "xiaomi_mimo", "xiaomi-mimo"),
        efforts=("none",),
    ),
)

# A provider also answers to its label ("xiaomi mimo").
_BY_NAME = {
    name: provider
    for provider in PROVIDERS
    for name in (provider.slug, *provider.aliases, provider.label.lower())
}


def find_provider(name: str) -> Provider | None:
    """The provider called ``name`` (slug, alias or label, in any case)."""
    return _BY_NAME.get(name.strip().lower())


def reasoning_efforts(provider: str, model: str) -> tuple[str, ...]:
    """Effort levels ``model`` accepts besides the provider's default."""
    found = find_provider(provider)
    if found is None:
        return EFFORT_LEVELS
    extra: tuple[str, ...] = ()
    if found.efforts == _GEMINI_EFFORTS:
        model = model.lower()
        if "2.5" in model or "gemini-2" in model:
            extra = ("minimal", "xhigh", "max")
        elif "flash" in model and "gemini-4" not in model:
            extra = ("minimal",)
    return tuple(level for level in EFFORT_LEVELS if level in found.efforts or level in extra)
