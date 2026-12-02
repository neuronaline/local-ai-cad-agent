"""Configuration loading for the local CAD agent."""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import yaml

_LOG = logging.getLogger(__name__)
_WARNED_KEYS: set[str] = set()

REASONING_EFFORTS = {"none", "minimal", "low", "medium", "high", "xhigh", "max"}
LLM_PROVIDERS = {
    "openrouter",
    "openai",
    "ollama",
    "gemini",
    "google",
    "vertex",
    "gcloud",
    "aistudio",
    "google_ai_studio",
    "google-ai-studio",
    "ai_studio",
    "mimo",
    "xiaomi",
    "xiaomi_mimo",
    "xiaomi-mimo",
}
_PROVIDER_ALIASES = {
    "google": "gemini",
    "gcloud": "vertex",
    "aistudio": "gemini",
    "google_ai_studio": "gemini",
    "google-ai-studio": "gemini",
    "ai_studio": "gemini",
    "xiaomi": "mimo",
    "xiaomi_mimo": "mimo",
    "xiaomi-mimo": "mimo",
    "xiaomi mimo": "mimo",
}
PROVIDER_LABELS = {
    "openrouter": "OpenRouter",
    "openai": "OpenAI",
    "ollama": "Ollama",
    "gemini": "Google AI Studio",
    "vertex": "Google Cloud Vertex AI",
    "google": "Google AI Studio",
    "aistudio": "Google AI Studio",
    "google_ai_studio": "Google AI Studio",
    "google-ai-studio": "Google AI Studio",
    "ai_studio": "Google AI Studio",
    "gcloud": "Google Cloud Vertex AI",
    "mimo": "Xiaomi MiMo",
    "xiaomi": "Xiaomi MiMo",
    "xiaomi_mimo": "Xiaomi MiMo",
    "xiaomi-mimo": "Xiaomi MiMo",
    "xiaomi mimo": "Xiaomi MiMo",
}
# Built-in default model per provider when config.yaml lists none.
_BUILTIN_MODELS = {
    "gemini": "gemini-3.8-flash",
    "vertex": "gemini-3.8-flash",
    "ollama": "qwen3.8:27b",
    "mimo": "mimo-v2.6-flash",
}


def canonical_provider(provider: str) -> str:
    """Map provider aliases (``google``, ``gcloud``) to their canonical slug."""
    slug = provider.strip().lower()
    return _PROVIDER_ALIASES.get(slug, slug)


@dataclass(frozen=True)
class ModelOption:
    """One entry of a provider's ``models`` block in ``config.yaml``.

    Every field is fully resolved at load time (model-level value, else the
    provider-level default) so selecting the option can overwrite the
    provider state wholesale. Routing fields only apply to OpenRouter.
    """

    provider: str  # canonical provider slug
    model: str
    label: str
    reasoning_effort: str | None = None
    provider_order: tuple[str, ...] = ()
    force_provider: bool = False
    reasoning_max_tokens: int | None = None
    context_length: int | None = None

    @property
    def key(self) -> str:
        return f"{self.provider}:{self.model}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "provider": self.provider,
            "provider_label": PROVIDER_LABELS[self.provider],
            "model": self.model,
            "label": self.label,
            "reasoning_effort": self.reasoning_effort,
            "context_length": self.context_length,
        }

DEFAULT_OPENROUTER_REASONING_MAX_TOKENS = 4096


@dataclass(frozen=True)
class Settings:
    workspace_root: Path = Path("/tmp/cad_workspace")
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    openrouter_model: str = ""
    openrouter_timeout_seconds: int = 300
    host: str = "127.0.0.1"
    port: int = 8000
    openrouter_app_title: str = "Local AI CAD Agent"
    openrouter_app_url: str = ""
    openrouter_session_prefix: str = "local-ai-cad-agent"
    openrouter_enable_anthropic_cache: bool = True
    openrouter_enable_gemini_cache: bool = True
    openrouter_reasoning_effort: str | None = None
    openrouter_reasoning_max_tokens: int | None = DEFAULT_OPENROUTER_REASONING_MAX_TOKENS
    openrouter_provider: str | None = None
    openrouter_force_provider: bool = False
    # Ordered list of OpenRouter provider routing slugs (highest priority
    # first), e.g. ``("z-ai/fp8", "novita/fp8", "deepinfra/fp4")``. When
    # non-empty this takes precedence over the legacy ``openrouter.provider``
    # string. OpenRouter walks the list and falls back to its own internal
    # pool if every entry is unavailable. An empty tuple means "no explicit
    # routing requested"; OpenRouter then picks automatically.
    openrouter_provider_order: tuple[str, ...] = ()
    # ── LLM provider selection ──
    llm_provider: str = "openrouter"
    # Optional secondary provider. When set, a transient LLM failure (network,
    # rate limit, server error, …) on the primary client triggers a single
    # retry against this fallback before the agent surfaces an error. User
    # cancellations never fall back. Leave as the empty string to disable.
    llm_fallback_provider: str = ""
    # OpenAI Chat Completions adapter.
    openai_base_url: str = "https://api.openai.com/v1"
    openai_model: str = ""
    openai_timeout_seconds: int = 300
    openai_reasoning_effort: str | None = None
    # Ollama local Chat Completions adapter.
    ollama_base_url: str = "http://localhost:11434/v1"
    ollama_model: str = "qwen3.8:27b"
    ollama_timeout_seconds: int = 300
    ollama_reasoning_effort: str | None = None
    # Gemini / Google AI Studio Interactions API adapter.
    gemini_base_url: str = "https://generativelanguage.googleapis.com"
    gemini_model: str = "gemini-3.8-flash"
    gemini_timeout_seconds: int = 300
    gemini_reasoning_effort: str | None = None
    gemini_store: bool = True
    gemini_auth_mode: str = "api_key"  # "api_key" | "gcloud"
    gemini_project_id: str = ""
    gemini_location: str = "us-central1"
    # Vertex AI / gcloud terminal authentication adapter.
    vertex_project_id: str = ""
    vertex_location: str = "us-central1"
    vertex_model: str = "gemini-3.8-flash"
    vertex_timeout_seconds: int = 300
    vertex_reasoning_effort: str | None = None
    # Xiaomi MiMo Chat Completions adapter.
    mimo_base_url: str = "https://api.xiaomimimo.com/v1"
    mimo_model: str = "mimo-v2.6-flash"
    mimo_timeout_seconds: int = 600
    mimo_reasoning_effort: str | None = None
    # ── end provider selection ──
    show_info_messages: bool = True
    agent_tool_call_limit: int = 12
    agent_max_concurrent_runs: int = 8
    agent_max_parallel_builds: int = 2
    revision_retention_count: int = 0  # 0 = unlimited, >0 = keep at most N revisions
    agent_debug_log_tool_errors: bool = True
    # When True, every agent run writes a redacted, append-only JSONL
    # trace of the tool loop (LLM requests, SSE chunks, tool calls, sandbox
    # subprocess I/O) to ``<project>/.cad-agent/activity.jsonl``. Off by
    # default; only enable when debugging model behaviour or wire-level
    # provider errors because the log can grow quickly.
    agent_log_tool_activity: bool = False
    # Runtime activity-log mode: "off", "debug", or "dataset". The config
    # alias ``log_mode: errors`` resolves to "off" plus
    # ``agent_debug_log_tool_errors`` (see ``_validate_log_activity``).
    agent_log_mode: str = "off"
    agent_came_to_my_senses: bool = True
    agent_malfunction_at_work: bool = False
    agent_senses_compact_model: str = ""
    # ── Review rendering settings (used by cad_build) ──
    # Multi-view rasterisation is the canonical eight-view + contact-sheet
    # output of ``cad_build``. The structured verdict (the
    # historical dedicated ``cad_review`` tool) was removed; nothing
    # auto-toggles on these flags.
    review_render_workers: int = 4
    review_required_views: int = 8
    # ── 3D preview viewer (Three.js grid plane) ──
    # Square ground grid in mm; ``size`` covers both X and Z, ``divisions``
    # is the cell count per side. Defaults match the previous hard-coded grid.
    viewer_grid_size: float = 200.0
    viewer_grid_divisions: int = 20
    llm_max_completion_tokens: int | None = 32768
    user_printer: str = ""
    user_nozzle: str = ""
    user_filament: str = "PLA"
    user_additional_info: str = ""
    openscad_bosl2_enabled: bool = True
    # ── Configured model catalog ──
    available_models: tuple[ModelOption, ...] = ()

    @property
    def active_model_key(self) -> str:
        """Return the composite ``<provider>:<model>`` key of the active model."""
        return f"{canonical_provider(self.llm_provider)}:{self.llm_model}"

    @property
    def llm_model(self) -> str:
        """Return the model name of the active provider."""
        provider = canonical_provider(self.llm_provider)
        if provider == "openai":
            return self.openai_model
        if provider == "ollama":
            return self.ollama_model
        if provider == "gemini":
            return self.gemini_model
        if provider == "vertex":
            return self.vertex_model
        if provider == "mimo":
            return self.mimo_model
        return self.openrouter_model

    @property
    def reasoning_effort(self) -> str | None:
        """Return the reasoning effort of the active provider."""
        provider = canonical_provider(self.llm_provider)
        if provider == "openai":
            return self.openai_reasoning_effort
        if provider == "ollama":
            return self.ollama_reasoning_effort
        if provider == "gemini":
            return self.gemini_reasoning_effort
        if provider == "vertex":
            return self.vertex_reasoning_effort
        if provider == "mimo":
            return self.mimo_reasoning_effort
        return self.openrouter_reasoning_effort

    @property
    def timeout_seconds(self) -> int:
        """Return the timeout in seconds of the active provider."""
        provider = canonical_provider(self.llm_provider)
        if provider == "openai":
            return self.openai_timeout_seconds
        if provider == "ollama":
            return self.ollama_timeout_seconds
        if provider == "gemini":
            return self.gemini_timeout_seconds
        if provider == "vertex":
            return self.vertex_timeout_seconds
        if provider == "mimo":
            return self.mimo_timeout_seconds
        return self.openrouter_timeout_seconds


def with_reasoning_effort(settings: Settings, effort: str | None) -> Settings:
    """Return a copy of ``settings`` with reasoning effort updated for the active provider."""
    cleaned = _optional_effort(effort)
    updates: dict[str, Any] = {}
    for provider in {settings.llm_provider, settings.llm_fallback_provider}:
        if not provider:
            continue
        if provider == "openai":
            updates["openai_reasoning_effort"] = cleaned
        elif provider == "ollama":
            updates["ollama_reasoning_effort"] = cleaned
        elif provider in ("gemini", "google"):
            updates["gemini_reasoning_effort"] = cleaned
        elif provider in ("vertex", "gcloud"):
            updates["vertex_reasoning_effort"] = cleaned
        elif provider in ("mimo", "xiaomi"):
            updates["mimo_reasoning_effort"] = cleaned
        elif provider == "openrouter":
            updates["openrouter_reasoning_effort"] = cleaned
    if not updates:
        updates["openrouter_reasoning_effort"] = cleaned
    return replace(settings, **updates)


def _model_option_updates(option: ModelOption) -> dict[str, Any]:
    """Settings fields that make ``option`` the active model of its provider."""
    p = option.provider
    updates: dict[str, Any] = {
        f"{p}_model": option.model,
        f"{p}_reasoning_effort": option.reasoning_effort,
    }
    if p == "openrouter":
        updates.update(
            openrouter_provider_order=option.provider_order,
            openrouter_force_provider=option.force_provider,
            openrouter_reasoning_max_tokens=option.reasoning_max_tokens,
        )
    return updates


def with_model_selection(settings: Settings, model_key: str) -> Settings:
    """Return a copy of ``settings`` with the catalog model ``model_key`` active.

    ``model_key`` is ``<provider>:<model>`` and must be one of
    ``settings.available_models``. The model's configured reasoning effort and
    (OpenRouter) upstream routing replace the provider's current values.
    """
    option = next((o for o in settings.available_models if o.key == model_key), None)
    if option is None:
        raise ValueError(f"Unknown model {model_key!r}; select one configured in config.yaml.")
    updates = {"llm_provider": option.provider, **_model_option_updates(option)}
    # Keep the ``fallback_provider != provider`` invariant enforced at load time.
    if canonical_provider(settings.llm_fallback_provider) == option.provider:
        updates["llm_fallback_provider"] = ""
    return replace(settings, **updates)


def with_user_preferences(
    settings: Settings,
    *,
    printer: str | None = None,
    nozzle: str | None = None,
    filament: str | None = None,
    additional_info: str | None = None,
) -> Settings:
    """Return a copy of ``settings`` with user hardware and printing preferences updated."""
    updates: dict[str, Any] = {}
    if printer is not None:
        updates["user_printer"] = str(printer).strip()
    if nozzle is not None:
        updates["user_nozzle"] = str(nozzle).strip()
    if filament is not None:
        updates["user_filament"] = str(filament).strip()
    if additional_info is not None:
        updates["user_additional_info"] = str(additional_info).strip()
    return replace(settings, **updates) if updates else settings


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as config_file:
        data = yaml.safe_load(config_file) or {}
    if not isinstance(data, dict):
        raise TypeError(f"Configuration must be a mapping: {path}")
    return data


def _strict_bool(value: Any, name: str) -> bool:
    """Reject stringly-typed boolean values so YAML quoted booleans fail fast."""
    if value is True or value is False:
        return value
    raise TypeError(f"{name} must be true or false, got {value!r} (quoted booleans like \"false\" are not supported).")


def _reject_unknown(mapping: Any, allowed: set[str], namespace: str) -> None:
    if not isinstance(mapping, dict):
        raise TypeError(f"{namespace} must be a mapping.")
    unknown = sorted(set(mapping) - allowed)
    if unknown:
        raise ValueError(f"Unknown {namespace} setting(s): {', '.join(unknown)}")


# Settings that are still accepted for backwards compatibility but are no
# longer consulted by the agent. Each key is logged once per process so a
# user adding the legacy key to ``config.yaml`` notices the warning in the
# server log instead of assuming the setting does something.
_DEPRECATED_KEYS: dict[str, tuple[str, str]] = {
    "review.max_cycles": (
        "review",
        "the structured review tool was removed; remove max_cycles from config.yaml.",
    ),
}


def _warn_deprecated(namespace: str, key: str) -> None:
    full_key = f"{namespace}.{key}"
    if full_key in _WARNED_KEYS:
        return
    _WARNED_KEYS.add(full_key)
    note = _DEPRECATED_KEYS.get(full_key, ("", "no longer used; remove from config.yaml."))[1]
    _LOG.warning(
        "Ignored deprecated setting %s: %s",
        full_key,
        note,
    )


def _validate_port(value: Any, name: str) -> int:
    try:
        port = int(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be an integer between 1 and 65535.") from error
    if port < 1 or port > 65535:
        raise ValueError(f"{name} must be between 1 and 65535, got {port}.")
    return port


def _validate_timeout_seconds(value: Any, name: str, default: int = 300) -> int:
    if value is None or value == "":
        return default
    return _positive_int(value, name)


def _parse_grid_extent(value: Any) -> tuple[float, int]:
    """Parse ``viewer.grid.size``/``viewer.grid.divisions`` into ``(size, divisions)``.

    Accepts either a mapping with explicit ``size`` / ``divisions`` keys or a
    bare numeric/string value for ``size`` (in mm). ``divisions`` always
    defaults to 20 to match the previous behaviour. The removed
    ``viewer.grid.extent`` mapping/string is accepted as a compatibility
    alias; its width remains the square grid size because that was also the
    dimension passed to Three.js previously.
    """
    size: float | None = None
    divisions: int | None = None
    if isinstance(value, dict):
        if "size" in value:
            size = float(value["size"])
        if "divisions" in value:
            divisions = int(value["divisions"])
        legacy_extent = value.get("extent")
        if size is None and legacy_extent is not None:
            if isinstance(legacy_extent, dict):
                legacy_size = legacy_extent.get("width", legacy_extent.get("depth"))
                if legacy_size is not None:
                    size = float(legacy_size)
                if divisions is None and "divisions" in legacy_extent:
                    divisions = int(legacy_extent["divisions"])
            elif isinstance(legacy_extent, str):
                parts = [part.strip() for part in legacy_extent.split("x")]
                if not 1 <= len(parts) <= 3 or any(not part for part in parts):
                    raise ValueError("viewer.grid.extent must contain 1 to 3 numbers.")
                size = float(parts[0])
                if divisions is None and len(parts) == 3:
                    divisions = int(float(parts[2]))
            elif isinstance(legacy_extent, (int, float)) and not isinstance(
                legacy_extent, bool
            ):
                size = float(legacy_extent)
            else:
                raise ValueError("viewer.grid.extent must be numeric or a mapping.")
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        size = float(value)
    elif isinstance(value, str):
        size = float(value.strip())
    elif value is None:
        pass
    else:
        raise ValueError("viewer.grid must be a number or a mapping with size/divisions.")
    if size is None:
        size = 200.0
    if divisions is None:
        divisions = 20
    if not math.isfinite(size) or size <= 0:
        raise ValueError("viewer.grid size must be a positive mm value.")
    if divisions < 1:
        raise ValueError("viewer.grid divisions must be a positive integer.")
    return size, divisions


def _parse_provider_spec(value: Any, name: str, default: str) -> tuple[str, str | None]:
    """Parse ``<provider>`` or ``<provider>:<model>`` into ``(provider, model)``."""
    spec = _optional_string(value)
    if spec is None:
        return default, None
    provider, sep, model = spec.partition(":")
    if provider.strip().lower() not in LLM_PROVIDERS:
        raise ValueError(
            f"{name} must be one of {sorted(LLM_PROVIDERS)} (optionally "
            f"'<provider>:<model>'), got {spec!r}."
        )
    model = model.strip()
    if sep and not model:
        raise ValueError(f"{name} model name cannot be empty.")
    return canonical_provider(provider), model or None


def _validate_auth_mode(val: Any, field_name: str) -> str:
    s = str(val or "api_key").strip().lower()
    if s not in ("api_key", "gcloud"):
        raise ValueError(f"{field_name} must be 'api_key' or 'gcloud', got {s!r}.")
    return s


_MODEL_KEYS = {"label", "reasoning_effort", "context_length"}
_OPENROUTER_MODEL_KEYS = _MODEL_KEYS | {"providers", "force_provider", "reasoning_max_tokens"}
_MIMO_MODEL_KEYS = _MODEL_KEYS | {"thinking", "think"}


def _parse_model_options(
    section: dict[str, Any], defaults: ModelOption
) -> list[ModelOption]:
    """Parse ``<provider>.models`` (mapping ``name -> settings`` or list of names).

    ``defaults`` carries the provider and its provider-level values, which
    apply to every key a model entry does not set itself.
    """
    raw = section.get("models")
    if raw is None:
        return []
    provider = defaults.provider
    if isinstance(raw, list):
        raw = dict.fromkeys(raw)
    if not isinstance(raw, dict):
        raise TypeError(f"{provider}.models must be a mapping of model name to settings.")
    if provider == "openrouter":
        allowed = _OPENROUTER_MODEL_KEYS
    elif provider in ("mimo", "xiaomi", "xiaomi_mimo", "xiaomi-mimo"):
        allowed = _MIMO_MODEL_KEYS
    else:
        allowed = _MODEL_KEYS
    options: list[ModelOption] = []
    for raw_name, cfg in raw.items():
        model = str(raw_name).strip()
        if not model:
            raise ValueError(f"{provider}.models contains an empty model name.")
        field = f"{provider}.models.{model}"
        cfg = {} if cfg is None else cfg
        _reject_unknown(cfg, allowed, field)
        order = (
            _parse_provider_order(cfg["providers"]) if "providers" in cfg else defaults.provider_order
        )
        force = (
            _strict_bool(cfg["force_provider"], f"{field}.force_provider")
            if "force_provider" in cfg
            else defaults.force_provider
        )
        if force and len(order) > 1:
            raise ValueError(f"{field}: force_provider=true requires at most one provider.")

        model_thinking = cfg.get("thinking")
        if model_thinking is None and "think" in cfg:
            model_thinking = cfg.get("think")
        if model_thinking is not None:
            if isinstance(model_thinking, bool):
                model_effort = "" if model_thinking else "none"
            else:
                model_effort = _optional_effort(model_thinking)
        elif "reasoning_effort" in cfg:
            model_effort = _optional_effort(cfg["reasoning_effort"])
        else:
            model_effort = defaults.reasoning_effort

        options.append(
            ModelOption(
                provider=provider,
                model=model,
                label=str(cfg.get("label") or model).strip(),
                reasoning_effort=model_effort,
                provider_order=order,
                force_provider=force,
                reasoning_max_tokens=(
                    _optional_non_negative_int(cfg["reasoning_max_tokens"], f"{field}.reasoning_max_tokens")
                    if "reasoning_max_tokens" in cfg
                    else defaults.reasoning_max_tokens
                ),
                context_length=(
                    _optional_positive_int(cfg["context_length"], f"{field}.context_length")
                    if "context_length" in cfg
                    else defaults.context_length
                ),
            )
        )
    return options


def load_settings(project_root: Path | None = None) -> Settings:
    project_root = project_root or Path(__file__).resolve().parents[1]
    config = _read_yaml(project_root / "config.yaml")
    llm = config.get("llm") or {}
    _reject_unknown(llm, {"provider", "fallback_provider", "max_completion_tokens"}, "llm")
    openrouter = config.get("openrouter") or {}
    openai = config.get("openai") or {}
    ollama = config.get("ollama") or {}
    gemini = (
        config.get("gemini")
        or config.get("google")
        or config.get("aistudio")
        or config.get("google_ai_studio")
        or config.get("google-ai-studio")
        or config.get("ai_studio")
        or {}
    )
    vertex = config.get("vertex") or config.get("gcloud") or {}
    mimo = (
        config.get("mimo")
        or config.get("xiaomi")
        or config.get("xiaomi_mimo")
        or config.get("xiaomi-mimo")
        or {}
    )
    server = config.get("server") or {}
    ui = config.get("ui") or {}
    agent = config.get("agent") or {}
    review = config.get("review") or {}
    viewer = config.get("viewer") or {}
    viewer_grid = viewer.get("grid") or {} if isinstance(viewer, dict) else {}
    user_cfg = config.get("user") or {}
    _reject_unknown(
        user_cfg,
        {"printer", "nozzle", "filament", "additional_info"},
        "user",
    )
    openscad_cfg = config.get("openscad") or {}
    _reject_unknown(openscad_cfg, {"bosl2"}, "openscad")
    bosl2_cfg = openscad_cfg.get("bosl2") or {}
    _reject_unknown(bosl2_cfg, {"enabled"}, "openscad.bosl2")
    openscad_bosl2_enabled = _strict_bool(
        bosl2_cfg.get("enabled", True), "openscad.bosl2.enabled"
    )
    _reject_unknown(
        ollama,
        {"base_url", "model", "models", "timeout_seconds", "reasoning_effort", "think", "context_length"},
        "ollama",
    )
    _reject_unknown(
        gemini,
        {
            "base_url",
            "model",
            "models",
            "timeout_seconds",
            "reasoning_effort",
            "store",
            "auth_mode",
            "project_id",
            "location",
            "context_length",
        },
        "gemini",
    )
    _reject_unknown(
        vertex,
        {"project_id", "location", "model", "models", "timeout_seconds", "reasoning_effort", "context_length"},
        "vertex",
    )
    _reject_unknown(
        mimo,
        {"base_url", "model", "models", "timeout_seconds", "reasoning_effort", "thinking", "think", "context_length"},
        "mimo",
    )
    _reject_unknown(
        agent,
        {
            "tool_call_limit",
            "revision_retention_count",
            "debug_log_tool_errors",
            "log_tool_activity",
            "log_mode",
            "max_concurrent_runs",
            "max_parallel_builds",
            "came_to_my_senses",
            "malfunction_at_work",
            "senses_compact_model",
        },
        "agent",
    )
    _reject_unknown(
        review,
        {"enabled", "render_workers", "required_views", "max_cycles"},
        "review",
    )
    # ``review.max_cycles`` is accepted for backward compatibility (legacy
    # configs keep loading) but ignored — the structured review verdict was
    # removed from the tool surface, so the auto-cycle loop no longer makes
    # sense. Emit a one-time warning so users notice the dead key in the
    # server log.
    if isinstance(review, dict) and "max_cycles" in review:
        _warn_deprecated("review", "max_cycles")

    # ``llm.provider`` selects the adapter AgentRunner uses; ``<provider>:<model>``
    # additionally pins that provider's default model. Settings for inactive
    # providers are still loaded so users can switch without losing them.
    llm_provider, pinned_model = _parse_provider_spec(
        llm.get("provider"), "llm.provider", "openrouter"
    )
    # ``llm.fallback_provider`` is optional. An empty value disables the
    # fallback path; any other value must still be a registered provider so a
    # misconfiguration fails at startup instead of mid-run.
    llm_fallback_provider, fallback_model = _parse_provider_spec(
        llm.get("fallback_provider"), "llm.fallback_provider", ""
    )
    if llm_fallback_provider == llm_provider:
        raise ValueError(
            "llm.fallback_provider must differ from llm.provider; "
            "leave it empty to disable fallback."
        )

    # OpenRouter provider routing: ``provider_order`` is the explicit,
    # priority-ordered list (highest first). It replaces the legacy
    # single-string ``provider`` setting so users can pin to multiple
    # upstreams in priority order instead of letting OpenRouter pick one
    # fallback internally. Empty list = no explicit routing; the legacy
    # ``provider`` string is consulted instead.
    openrouter_provider_order = _parse_provider_order(openrouter.get("provider_order"))
    if openrouter_provider_order and openrouter.get("provider"):
        _LOG.warning(
            "Both openrouter.provider_order and openrouter.provider are set; "
            "provider_order takes precedence."
        )
    # ``force_provider`` only pins to a single upstream; listing more than
    # one entry under ``provider_order`` is the new "let OpenRouter walk the
    # list" mechanism and is incompatible with pinning. Fail at startup so a
    # misconfigured ``config.yaml`` cannot silently degrade into
    # ``provider.only: [<first entry>]``.
    if (
        len(openrouter_provider_order) > 1
        and bool(openrouter.get("force_provider", False))
    ):
        raise ValueError(
            "openrouter.force_provider=true requires exactly one provider; "
            "remove force_provider (or shorten provider_order to one entry) "
            "to use an ordered fallback list."
        )

    # Each provider keeps its own model; ``settings.llm_model`` returns the
    # active one so callers do not need to branch on the provider.
    grid_size, grid_divisions = _parse_grid_extent(viewer_grid)
    (
        agent_log_tool_activity,
        agent_log_mode,
        agent_debug_log_tool_errors,
    ) = _validate_log_activity(
        # Omitted ``log_mode`` means "errors" (debug-errors.jsonl only),
        # matching the ``Settings`` dataclass defaults.
        agent.get("log_mode", "errors"),
        _strict_bool(agent.get("log_tool_activity", False), "agent.log_tool_activity"),
        _strict_bool(
            agent.get("debug_log_tool_errors", False), "agent.debug_log_tool_errors"
        ),
    )

    ollama_reasoning_effort = _optional_effort(ollama.get("reasoning_effort"))
    if ollama_reasoning_effort is None and "think" in ollama:
        think_val = ollama.get("think")
        if isinstance(think_val, bool):
            ollama_reasoning_effort = "high" if think_val else None
        elif think_val is not None:
            ollama_reasoning_effort = _optional_effort(think_val)

    openrouter_force_provider = _strict_bool(
        openrouter.get("force_provider", False), "openrouter.force_provider"
    )
    raw_openrouter_reasoning_max = openrouter.get("reasoning_max_tokens")
    if raw_openrouter_reasoning_max is None and isinstance(openrouter.get("reasoning"), dict):
        raw_openrouter_reasoning_max = openrouter.get("reasoning", {}).get("max_tokens")

    if raw_openrouter_reasoning_max is not None:
        openrouter_reasoning_max_tokens = _optional_non_negative_int(
            raw_openrouter_reasoning_max,
            "openrouter.reasoning_max_tokens",
        )
    else:
        openrouter_reasoning_max_tokens = DEFAULT_OPENROUTER_REASONING_MAX_TOKENS

    # Model catalog: each provider's ``models`` block, ordered as the provider
    # sections appear in config.yaml. Provider-level values are the defaults
    # every model entry inherits.
    sections = {
        "openrouter": openrouter,
        "openai": openai,
        "ollama": ollama,
        "gemini": gemini,
        "vertex": vertex,
        "mimo": mimo,
    }
    provider_defaults = {
        name: ModelOption(
            provider=name,
            model="",
            label="",
            reasoning_effort=_optional_effort(section.get("reasoning_effort")),
            context_length=_optional_positive_int(
                section.get("context_length"), f"{name}.context_length"
            ),
        )
        for name, section in sections.items()
    }
    provider_defaults["ollama"] = replace(
        provider_defaults["ollama"], reasoning_effort=ollama_reasoning_effort
    )
    mimo_thinking = mimo.get("thinking")
    if mimo_thinking is None and "think" in mimo:
        mimo_thinking = mimo.get("think")
    if mimo_thinking is not None:
        if isinstance(mimo_thinking, bool):
            mimo_default_effort = "" if mimo_thinking else "none"
        else:
            mimo_default_effort = _optional_effort(mimo_thinking)
    else:
        mimo_default_effort = _optional_effort(mimo.get("reasoning_effort"))
    provider_defaults["mimo"] = replace(
        provider_defaults["mimo"], reasoning_effort=mimo_default_effort
    )
    provider_defaults["openrouter"] = replace(
        provider_defaults["openrouter"],
        provider_order=openrouter_provider_order,
        force_provider=openrouter_force_provider,
        reasoning_max_tokens=openrouter_reasoning_max_tokens,
    )
    pinned = {llm_provider: pinned_model, llm_fallback_provider: fallback_model}
    in_use = {llm_provider, llm_fallback_provider}
    catalog: list[ModelOption] = []
    active_options: list[ModelOption] = []
    for name in dict.fromkeys([*map(canonical_provider, map(str, config)), *sections]):
        if name not in sections:
            continue
        section, defaults = sections[name], provider_defaults[name]
        options = _parse_model_options(section, defaults)
        # Default model: pinned via llm.* > legacy ``model`` key > first listed > built-in.
        default_model = (
            pinned.get(name)
            or _optional_string(section.get("model"))
            or (options[0].model if options else _BUILTIN_MODELS.get(name, ""))
        )
        active = next((o for o in options if o.model == default_model), None)
        if active is None and default_model:
            active = replace(defaults, model=default_model, label=default_model)
            # Only surface unlisted defaults for configured or in-use providers.
            if section or name in in_use:
                options.insert(0, active)
        catalog.extend(options)
        if active is not None:
            active_options.append(active)

    settings = Settings(
        workspace_root=Path(config.get("workspace_root", "~/CAD-Agent-Projects")).expanduser(),
        openrouter_base_url=str(openrouter.get("base_url", "https://openrouter.ai/api/v1")).rstrip("/"),
        openrouter_timeout_seconds=_validate_timeout_seconds(openrouter.get("timeout_seconds"), "openrouter.timeout_seconds"),
        host=str(server.get("host", "127.0.0.1")),
        port=_validate_port(server.get("port", 8000), "server.port"),
        openrouter_app_title=str(openrouter.get("app_title", "Local AI CAD Agent")),
        openrouter_app_url=str(openrouter.get("app_url", "")).rstrip("/"),
        openrouter_session_prefix=str(openrouter.get("session_prefix", "local-ai-cad-agent")),
        openrouter_enable_anthropic_cache=_strict_bool(openrouter.get("enable_anthropic_cache", True), "openrouter.enable_anthropic_cache"),
        openrouter_enable_gemini_cache=_strict_bool(openrouter.get("enable_gemini_cache", True), "openrouter.enable_gemini_cache"),
        openrouter_reasoning_effort=provider_defaults["openrouter"].reasoning_effort,
        openrouter_reasoning_max_tokens=openrouter_reasoning_max_tokens,
        openrouter_provider=_optional_string(openrouter.get("provider")),
        openrouter_force_provider=openrouter_force_provider,
        openrouter_provider_order=openrouter_provider_order,
        llm_provider=llm_provider,
        llm_fallback_provider=llm_fallback_provider,
        openai_base_url=str(openai.get("base_url", "https://api.openai.com/v1")).rstrip("/"),
        openai_timeout_seconds=_validate_timeout_seconds(openai.get("timeout_seconds"), "openai.timeout_seconds"),
        openai_reasoning_effort=provider_defaults["openai"].reasoning_effort,
        ollama_base_url=str(ollama.get("base_url") or "http://localhost:11434/v1").rstrip("/"),
        ollama_timeout_seconds=_validate_timeout_seconds(ollama.get("timeout_seconds"), "ollama.timeout_seconds"),
        ollama_reasoning_effort=ollama_reasoning_effort,
        gemini_base_url=str(gemini.get("base_url") or "https://generativelanguage.googleapis.com").rstrip("/"),
        gemini_timeout_seconds=_validate_timeout_seconds(gemini.get("timeout_seconds"), "gemini.timeout_seconds"),
        gemini_reasoning_effort=provider_defaults["gemini"].reasoning_effort,
        gemini_store=_strict_bool(gemini.get("store", True), "gemini.store"),
        gemini_auth_mode=_validate_auth_mode(gemini.get("auth_mode"), "gemini.auth_mode"),
        gemini_project_id=str(gemini.get("project_id") or "").strip(),
        gemini_location=str(gemini.get("location") or "us-central1").strip(),
        vertex_project_id=str(vertex.get("project_id") or "").strip(),
        vertex_location=str(vertex.get("location") or "us-central1").strip(),
        vertex_timeout_seconds=_validate_timeout_seconds(vertex.get("timeout_seconds"), "vertex.timeout_seconds"),
        vertex_reasoning_effort=provider_defaults["vertex"].reasoning_effort,
        mimo_base_url=str(mimo.get("base_url") or "https://api.xiaomimimo.com/v1").rstrip("/"),
        mimo_timeout_seconds=_validate_timeout_seconds(mimo.get("timeout_seconds"), "mimo.timeout_seconds", default=600),
        mimo_reasoning_effort=provider_defaults["mimo"].reasoning_effort,
        show_info_messages=_strict_bool(ui.get("show_info_messages", True), "ui.show_info_messages"),
        agent_tool_call_limit=_positive_int(agent.get("tool_call_limit", 12), "agent.tool_call_limit"),
        agent_max_concurrent_runs=min(
            32, _positive_int(agent.get("max_concurrent_runs", 8), "agent.max_concurrent_runs")
        ),
        agent_max_parallel_builds=min(
            16, _positive_int(agent.get("max_parallel_builds", 2), "agent.max_parallel_builds")
        ),
        revision_retention_count=_non_negative_int(agent.get("revision_retention_count", 0), "agent.revision_retention_count"),
        agent_debug_log_tool_errors=agent_debug_log_tool_errors,
        agent_log_tool_activity=agent_log_tool_activity,
        agent_log_mode=agent_log_mode,
        agent_came_to_my_senses=_strict_bool(
            agent.get("came_to_my_senses", True), "agent.came_to_my_senses"
        ),
        agent_malfunction_at_work=_strict_bool(
            agent.get("malfunction_at_work", False), "agent.malfunction_at_work"
        ),
        agent_senses_compact_model=str(agent.get("senses_compact_model") or "").strip(),
        review_render_workers=_positive_int(
            review.get("render_workers", 4), "review.render_workers"
        ),
        review_required_views=_positive_int(
            review.get("required_views", 8), "review.required_views"
        ),
        viewer_grid_size=grid_size,
        viewer_grid_divisions=grid_divisions,
        llm_max_completion_tokens=_optional_positive_int(
            llm.get("max_completion_tokens", 32768), "llm.max_completion_tokens"
        ),
        user_printer=str(user_cfg.get("printer") or "").strip(),
        user_nozzle=str(user_cfg.get("nozzle") or "").strip(),
        user_filament=(
            str(user_cfg["filament"]).strip()
            if "filament" in user_cfg and user_cfg["filament"] is not None
            else "PLA"
        ),
        user_additional_info=str(user_cfg.get("additional_info") or "").strip(),
        openscad_bosl2_enabled=openscad_bosl2_enabled,
        available_models=tuple(catalog),
    )
    # Activate each provider's default model (its effort/routing override the
    # provider-level values exactly as a later UI selection would).
    active_updates: dict[str, Any] = {}
    for option in active_options:
        active_updates.update(_model_option_updates(option))
    return replace(settings, **active_updates)


def _optional_string(value: Any) -> str | None:
    value = str(value).strip() if value is not None else ""
    return value or None


def _parse_provider_order(value: Any) -> tuple[str, ...]:
    """Validate ``openrouter.provider_order`` from ``config.yaml``.

    Returns an ordered tuple of OpenRouter provider routing slugs (highest
    priority first). ``None``/missing/empty list → empty tuple, which makes
    the loader fall back to the legacy ``openrouter.provider`` string.
    Non-string or whitespace-only entries are rejected so a typo never
    silently drops a fallback from the list.
    """
    if value is None:
        return ()
    if isinstance(value, str):
        # Treat a bare string as a single-element list for forgiveness; an
        # accidental ``provider_order: z-ai/fp8`` should not break startup.
        candidates = [value]
    elif isinstance(value, list):
        candidates = value
    else:
        raise TypeError(
            "openrouter.provider_order must be a list of provider slugs "
            "(e.g. ['z-ai/fp8', 'novita/fp8', 'deepinfra/fp4'])."
        )
    cleaned: list[str] = []
    for entry in candidates:
        if not isinstance(entry, str):
            raise TypeError(
                "openrouter.provider_order entries must be strings; "
                f"got {type(entry).__name__}."
            )
        slug = entry.strip()
        if not slug:
            raise ValueError(
                "openrouter.provider_order entries must be non-empty strings."
            )
        cleaned.append(slug)
    if len(set(cleaned)) != len(cleaned):
        raise ValueError(
            "openrouter.provider_order must not contain duplicate entries."
        )
    return tuple(cleaned)


def _optional_effort(value: Any) -> str | None:
    effort = _optional_string(value)
    if effort is None:
        return None
    cleaned = effort.lower()
    if cleaned in ("enabled", "true", "on"):
        return ""
    if cleaned in ("disabled", "false", "off"):
        return "none"
    if cleaned not in REASONING_EFFORTS:
        raise ValueError(
            "reasoning_effort must be none, minimal, low, medium, high, xhigh, max, enabled, or disabled."
        )
    return cleaned


def _positive_int(value: Any, name: str) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a positive integer.") from error
    if number < 1:
        raise ValueError(f"{name} must be a positive integer.")
    return number


def _non_negative_int(value: Any, name: str) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a non-negative integer.") from error
    if number < 0:
        raise ValueError(f"{name} must be a non-negative integer.")
    return number


def _optional_positive_int(value: Any, name: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, str):
        value = value.strip()
        if not value:
            return None
    try:
        number = int(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a positive integer.") from error
    if number == 0:
        return None
    if number < 0:
        raise ValueError(f"{name} must be a positive integer.")
    return number


def _optional_non_negative_int(value: Any, name: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, str):
        value = value.strip()
        if not value:
            return None
    try:
        number = int(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a non-negative integer.") from error
    if number < 0:
        raise ValueError(f"{name} must be a non-negative integer.")
    return number


def _validate_log_activity(
    log_mode_raw: Any,
    log_tool_activity: bool,
    debug_log_tool_errors: bool = False,
) -> tuple[bool, str, bool]:
    if log_mode_raw is None:
        mode = "debug" if log_tool_activity else "off"
        return log_tool_activity, mode, debug_log_tool_errors
    if log_mode_raw is False:
        mode = "off"
    elif log_mode_raw is True:
        mode = "debug"
    else:
        mode = str(log_mode_raw).strip().lower()
    if mode not in {"off", "errors", "debug", "dataset"}:
        raise ValueError(
            f"agent.log_mode must be 'off', 'errors', 'debug', or 'dataset', got {log_mode_raw!r}."
        )
    if mode == "errors":
        return log_tool_activity, "debug" if log_tool_activity else "off", True
    return mode != "off", mode, debug_log_tool_errors
