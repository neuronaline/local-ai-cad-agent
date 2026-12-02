"""Provider account balance and spent credit tracking service.

Queries provider APIs to retrieve account balances, spent credits, and
connection status across supported LLM providers:
- OpenRouter: ``/credits`` and ``/auth/key`` (or ``/key``)
- Xiaomi MiMo: ``/platform/balance`` and ``/platform/billing/daily``
- OpenAI: optional ``OPENAI_ADMIN_KEY`` via ``/organization/costs`` (or ``/models`` probe)
- Google AI Studio (Gemini) / Vertex AI: connectivity/auth status (no billing API)
- Ollama: local / free
"""
from __future__ import annotations

import logging
import math
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from typing import Any

import httpx

from agent.settings import PROVIDER_LABELS, Settings, canonical_provider

_LOG = logging.getLogger(__name__)

_CACHE_TTL_SECONDS = 30.0
_balance_cache: dict[str, tuple[float, dict[str, Any]]] = {}
_cache_lock = threading.Lock()


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _to_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        parsed = float(value)
    except (ValueError, TypeError):
        return None
    if not math.isfinite(parsed):
        return None
    return parsed


def _round_opt(value: Any, digits: int = 4) -> float | None:
    parsed = _to_float(value)
    return round(parsed, digits) if parsed is not None else None


def _utc_period_dates() -> tuple[date, date, date, date]:
    """Return ``(today, week_start, month_start, query_start)`` in UTC.

    ``query_start`` is the earlier of the current UTC week start (Monday) and
    month start, so one query covers both periods (always within 31 days).
    """
    today = datetime.now(timezone.utc).date()
    week_start = today - timedelta(days=today.weekday())
    month_start = today.replace(day=1)
    return today, week_start, month_start, min(week_start, month_start)


def fetch_provider_balance(
    settings: Settings,
    provider: str | None = None,
    force_refresh: bool = False,
) -> dict[str, Any]:
    """Retrieve the current account and key balance for the specified or active LLM provider.

    Caches results per provider for 30 seconds unless ``force_refresh`` is True.
    """
    target_provider = canonical_provider(provider or settings.llm_provider)
    now = time.monotonic()

    if not force_refresh:
        with _cache_lock:
            cached = _balance_cache.get(target_provider)
            if cached and (now - cached[0]) < _CACHE_TTL_SECONDS:
                return dict(cached[1])

    result: dict[str, Any]

    if target_provider == "openrouter":
        result = _fetch_openrouter_balance(settings)
    elif target_provider == "mimo":
        result = _fetch_mimo_balance(settings)
    elif target_provider == "openai":
        result = _fetch_openai_balance(settings)
    elif target_provider == "gemini":
        result = _fetch_gemini_balance(settings)
    elif target_provider == "vertex":
        result = _fetch_vertex_balance(settings)
    elif target_provider == "ollama":
        result = {
            "provider": "ollama",
            "supported": True,
            "has_balance_api": False,
            "is_local": True,
            "status": "active",
            "currency": "USD",
            "balance": 0.0,
            "total_spent": 0.0,
            "key_spent": 0.0,
            "label": "Ollama (Local / Free)",
            "note": "Local inference via Ollama incurs no API charges.",
        }
    else:
        result = {
            "provider": target_provider,
            "supported": False,
            "has_balance_api": False,
            "status": "unsupported",
            "currency": "USD",
            "reason": f"Provider '{target_provider}' does not expose an account balance API for standard keys.",
        }

    result.setdefault("updated_at", _utc_now_iso())

    with _cache_lock:
        _balance_cache[target_provider] = (time.monotonic(), result)

    return dict(result)


def configured_providers(settings: Settings) -> list[str]:
    """Return distinct canonical providers configured in ``settings`` in display order.

    Places the active primary provider first, followed by any configured
    fallback provider and any additional providers present in ``available_models``.
    """
    providers: list[str] = []
    seen: set[str] = set()

    def _add(raw: str | None) -> None:
        if not raw or not str(raw).strip():
            return
        token = str(raw).strip()
        if ":" in token:
            token = token.split(":", 1)[0].strip()
        canon = canonical_provider(token)
        if canon and canon not in seen:
            seen.add(canon)
            providers.append(canon)

    _add(getattr(settings, "llm_provider", None))
    _add(getattr(settings, "llm_fallback_provider", None))
    for option in getattr(settings, "available_models", ()) or ():
        _add(getattr(option, "provider", None))
    return providers


def fetch_all_provider_balances(
    settings: Settings,
    force_refresh: bool = False,
) -> list[dict[str, Any]]:
    """Concurrently fetch balance/status info for every configured provider."""
    providers = configured_providers(settings)
    if not providers:
        return []

    def _safe_fetch(provider_name: str) -> dict[str, Any]:
        try:
            return fetch_provider_balance(
                settings, provider=provider_name, force_refresh=force_refresh
            )
        except Exception as exc:  # noqa: BLE001
            _LOG.warning("Failed to fetch balance for provider '%s': %s", provider_name, exc)
            return {
                "provider": provider_name,
                "supported": True,
                "has_balance_api": False,
                "status": "error",
                "label": PROVIDER_LABELS.get(provider_name, provider_name),
                "currency": "USD",
                "error": str(exc),
                "updated_at": _utc_now_iso(),
            }

    if len(providers) == 1:
        return [_safe_fetch(providers[0])]

    with ThreadPoolExecutor(max_workers=min(4, len(providers))) as pool:
        return list(pool.map(_safe_fetch, providers))


def _fetch_openrouter_balance(settings: Settings) -> dict[str, Any]:
    """Query OpenRouter credit and key usage endpoints."""
    api_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    if not api_key:
        return {
            "provider": "openrouter",
            "supported": True,
            "has_balance_api": True,
            "status": "unconfigured",
            "label": "OpenRouter",
            "error": "OPENROUTER_API_KEY is not set in environment or .env.",
            "currency": "USD",
        }

    base = (settings.openrouter_base_url or "https://openrouter.ai/api/v1").rstrip("/")
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    credits_data: dict[str, Any] = {}
    key_data: dict[str, Any] = {}
    error_msg: str | None = None

    with httpx.Client(timeout=6.0) as client:
        # 1. Query /credits endpoint for total account balance
        try:
            resp = client.get(f"{base}/credits", headers=headers)
            if resp.status_code == 200:
                data = resp.json().get("data")
                if isinstance(data, dict):
                    credits_data = data
            elif resp.status_code not in (401, 403):
                _LOG.warning(
                    "OpenRouter /credits returned status %d: %s",
                    resp.status_code,
                    resp.text[:200],
                )
        except (httpx.HTTPError, OSError, ValueError) as exc:
            _LOG.debug("OpenRouter /credits request failed: %s", exc)

        # 2. Query /auth/key (or /key) endpoint for key-specific limits and usage
        for key_endpoint in (f"{base}/auth/key", f"{base}/key"):
            try:
                resp = client.get(key_endpoint, headers=headers)
                if resp.status_code == 200:
                    data = resp.json().get("data")
                    if isinstance(data, dict):
                        key_data = data
                        error_msg = None
                        break
                elif resp.status_code in (401, 403):
                    error_msg = f"HTTP {resp.status_code}: Invalid or unauthorized API key."
                    break
                else:
                    error_msg = f"HTTP {resp.status_code}: {resp.text[:120]}"
            except (httpx.HTTPError, OSError, ValueError) as exc:
                _LOG.debug("OpenRouter %s request failed: %s", key_endpoint, exc)
                if not error_msg:
                    error_msg = str(exc)

    if not credits_data and not key_data:
        return {
            "provider": "openrouter",
            "supported": True,
            "has_balance_api": True,
            "status": "error",
            "label": "OpenRouter",
            "error": error_msg or "Failed to connect to OpenRouter API.",
            "currency": "USD",
        }

    total_credits = _to_float(credits_data.get("total_credits"))
    total_usage = _to_float(credits_data.get("total_usage"))

    key_usage = _to_float(key_data.get("usage"))
    key_limit = _to_float(key_data.get("limit"))
    limit_remaining = _to_float(key_data.get("limit_remaining"))
    eff_budget = key_data.get("effective_budget")
    eff_remaining = (
        _to_float(eff_budget.get("remaining_usd"))
        if isinstance(eff_budget, dict)
        else None
    )
    usage_daily = _to_float(key_data.get("usage_daily"))
    usage_weekly = _to_float(key_data.get("usage_weekly"))
    usage_monthly = _to_float(key_data.get("usage_monthly"))
    is_free_tier = bool(key_data.get("is_free_tier", False))
    key_label = key_data.get("label") or key_data.get("name")

    # Remaining balance calculation (prioritize account credits, then key limit remaining)
    balance: float | None = None
    if total_credits is not None and total_usage is not None:
        balance = max(0.0, total_credits - total_usage)
    elif limit_remaining is not None:
        balance = max(0.0, limit_remaining)
    elif eff_remaining is not None:
        balance = max(0.0, eff_remaining)
    elif key_limit is not None and key_usage is not None:
        balance = max(0.0, key_limit - key_usage)

    return {
        "provider": "openrouter",
        "supported": True,
        "has_balance_api": True,
        "status": "active",
        "currency": "USD",
        "balance": _round_opt(balance),
        "total_credits": _round_opt(total_credits),
        "total_spent": _round_opt(total_usage),
        "key_spent": _round_opt(key_usage),
        "key_limit": _round_opt(key_limit),
        "limit_remaining": _round_opt(limit_remaining),
        "usage_daily": _round_opt(usage_daily),
        "usage_weekly": _round_opt(usage_weekly),
        "usage_monthly": _round_opt(usage_monthly),
        "is_free_tier": is_free_tier,
        "label": key_label or "OpenRouter Key",
        "error": error_msg,
    }


def _fetch_mimo_balance(settings: Settings) -> dict[str, Any]:
    """Query Xiaomi MiMo Finance API (/platform/balance & /platform/billing/daily).

    Falls back to ``/models`` connectivity verification if the Finance endpoints
    are unavailable on a custom base URL or plan type.
    """
    api_key = os.getenv("MIMO_API_KEY", "").strip()
    if not api_key:
        return {
            "provider": "mimo",
            "supported": True,
            "has_balance_api": True,
            "status": "unconfigured",
            "label": "Xiaomi MiMo",
            "model": settings.mimo_model,
            "currency": "USD",
            "error": "MIMO_API_KEY is not set in environment or .env.",
        }

    base = (settings.mimo_base_url or "https://api.xiaomimimo.com/v1").rstrip("/")
    headers = {
        "Authorization": f"Bearer {api_key}",
        "api-key": api_key,
        "Accept": "application/json",
    }

    with httpx.Client(timeout=6.0) as client:
        # 1. Query Finance balance endpoint
        balance_entry: dict[str, Any] | None = None
        is_available: bool | None = None
        try:
            resp = client.get(f"{base}/platform/balance", headers=headers)
            if resp.status_code == 200:
                payload = resp.json()
                infos = payload.get("balance_infos") if isinstance(payload, dict) else None
                if isinstance(infos, list) and infos:
                    dict_infos = [item for item in infos if isinstance(item, dict)]
                    if dict_infos:
                        balance_entry = next(
                            (
                                item
                                for item in dict_infos
                                if str(item.get("currency", "")).upper() == "USD"
                            ),
                            dict_infos[0],
                        )
                        if "is_available" in payload:
                            is_available = bool(payload.get("is_available"))
            elif resp.status_code in (401, 403):
                err_msg = f"HTTP {resp.status_code}: {resp.text[:150]}"
                _LOG.warning("Xiaomi MiMo /platform/balance returned %s", err_msg)
                return {
                    "provider": "mimo",
                    "supported": True,
                    "has_balance_api": True,
                    "status": "error",
                    "label": "Xiaomi MiMo (Invalid Key)",
                    "model": settings.mimo_model,
                    "currency": "USD",
                    "error": err_msg,
                }
            else:
                _LOG.debug(
                    "Xiaomi MiMo /platform/balance returned HTTP %d; falling back to /models probe.",
                    resp.status_code,
                )
        except (httpx.HTTPError, OSError, ValueError) as exc:
            _LOG.debug("Xiaomi MiMo /platform/balance failed: %s", exc)
            return {
                "provider": "mimo",
                "supported": True,
                "has_balance_api": True,
                "status": "error",
                "label": "Xiaomi MiMo (Connection Error)",
                "model": settings.mimo_model,
                "currency": "USD",
                "error": f"Failed to reach Xiaomi MiMo API: {exc}",
            }

        if balance_entry is None:
            return _probe_mimo_models(client, base, headers, settings.mimo_model)

        currency = str(balance_entry.get("currency") or "USD").upper()
        cash_balance = _to_float(balance_entry.get("cash_balance"))
        gift_balance = _to_float(balance_entry.get("gift_balance"))
        frozen_balance = _to_float(balance_entry.get("frozen_balance"))
        credit_limit = _to_float(balance_entry.get("credit_limit"))
        credit_available = _to_float(balance_entry.get("credit_available"))
        total_available = _to_float(balance_entry.get("total_available"))
        balance = total_available
        if balance is None and (cash_balance is not None or gift_balance is not None):
            balance = max(0.0, (cash_balance or 0.0) + (gift_balance or 0.0) - (frozen_balance or 0.0))

        # 2. Query daily billing records for today / current UTC week / current UTC month
        usage_daily: float | None = None
        usage_weekly: float | None = None
        usage_monthly: float | None = None
        today, week_start, month_start, query_start = _utc_period_dates()
        try:
            bill_resp = client.get(
                f"{base}/platform/billing/daily",
                headers=headers,
                params={
                    "start_date": query_start.isoformat(),
                    "end_date": today.isoformat(),
                },
            )
            if bill_resp.status_code == 200:
                bill_payload = bill_resp.json()
                records = bill_payload.get("data") if isinstance(bill_payload, dict) else None
                if isinstance(records, list):
                    daily_sum = 0.0
                    weekly_sum = 0.0
                    monthly_sum = 0.0
                    for rec in records:
                        if not isinstance(rec, dict):
                            continue
                        rec_curr = str(rec.get("currency") or currency).upper()
                        if rec_curr != currency:
                            continue
                        raw_date = str(rec.get("date") or "").strip()
                        try:
                            rec_date = date.fromisoformat(raw_date)
                        except ValueError:
                            continue
                        final_paid = _to_float(rec.get("final_paid_amount"))
                        gift_used = _to_float(rec.get("gift_amount"))
                        orig = _to_float(rec.get("original_amount"))
                        disc = _to_float(rec.get("discount_amount"))
                        if final_paid is not None:
                            day_spend = max(0.0, final_paid + (gift_used or 0.0))
                        elif orig is not None:
                            day_spend = max(0.0, orig - (disc or 0.0))
                        else:
                            continue
                        if rec_date == today:
                            daily_sum += day_spend
                        if week_start <= rec_date <= today:
                            weekly_sum += day_spend
                        if month_start <= rec_date <= today:
                            monthly_sum += day_spend
                    usage_daily = daily_sum
                    usage_weekly = weekly_sum
                    usage_monthly = monthly_sum
            else:
                _LOG.debug(
                    "Xiaomi MiMo /platform/billing/daily returned HTTP %d",
                    bill_resp.status_code,
                )
        except (httpx.HTTPError, OSError, ValueError) as exc:
            _LOG.debug("Xiaomi MiMo /platform/billing/daily failed: %s", exc)

        return {
            "provider": "mimo",
            "supported": True,
            "has_balance_api": True,
            "status": "active",
            "label": "Xiaomi MiMo",
            "model": settings.mimo_model,
            "currency": currency,
            "balance": _round_opt(balance),
            "cash_balance": _round_opt(cash_balance),
            "gift_balance": _round_opt(gift_balance),
            "frozen_balance": _round_opt(frozen_balance),
            "credit_limit": _round_opt(credit_limit),
            "credit_available": _round_opt(credit_available),
            "is_available": is_available,
            "usage_daily": _round_opt(usage_daily),
            "usage_weekly": _round_opt(usage_weekly),
            "usage_monthly": _round_opt(usage_monthly),
        }


def _probe_mimo_models(
    client: httpx.Client,
    base: str,
    headers: dict[str, str],
    model: str,
) -> dict[str, Any]:
    """Fallback connectivity probe when MiMo Finance endpoints are unavailable."""
    try:
        resp = client.get(f"{base}/models", headers=headers)
        if resp.status_code == 200:
            return {
                "provider": "mimo",
                "supported": True,
                "has_balance_api": False,
                "status": "active",
                "label": "Xiaomi MiMo",
                "model": model,
                "currency": "USD",
                "note": "Finance balance API not available on this MiMo endpoint/plan.",
            }
        err_msg = f"HTTP {resp.status_code}: {resp.text[:150]}"
        _LOG.warning("Xiaomi MiMo /models probe returned %s", err_msg)
        return {
            "provider": "mimo",
            "supported": True,
            "has_balance_api": False,
            "status": "error",
            "label": "Xiaomi MiMo (Invalid Key)" if resp.status_code in (400, 401, 403) else "Xiaomi MiMo (Error)",
            "model": model,
            "currency": "USD",
            "error": err_msg,
        }
    except (httpx.HTTPError, OSError, ValueError) as exc:
        _LOG.debug("Xiaomi MiMo probe connection failed: %s", exc)
        return {
            "provider": "mimo",
            "supported": True,
            "has_balance_api": False,
            "status": "error",
            "label": "Xiaomi MiMo (Connection Error)",
            "model": model,
            "currency": "USD",
            "error": f"Failed to reach Xiaomi MiMo API: {exc}",
        }


def _fetch_openai_balance(settings: Settings) -> dict[str, Any]:
    """Query OpenAI organization costs (when OPENAI_ADMIN_KEY is set) or verify key status."""
    admin_key = os.getenv("OPENAI_ADMIN_KEY", "").strip()
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    base = (settings.openai_base_url or "https://api.openai.com/v1").rstrip("/")

    if not admin_key and not api_key:
        return {
            "provider": "openai",
            "supported": True,
            "has_balance_api": False,
            "status": "unconfigured",
            "label": "OpenAI",
            "model": settings.openai_model,
            "currency": "USD",
            "error": "OPENAI_API_KEY is not set in environment or .env.",
        }

    if admin_key:
        today, week_start, month_start, query_start = _utc_period_dates()
        start_ts = int(
            datetime(
                query_start.year,
                query_start.month,
                query_start.day,
                tzinfo=timezone.utc,
            ).timestamp()
        )
        headers = {
            "Authorization": f"Bearer {admin_key}",
            "Accept": "application/json",
        }
        daily_sum = 0.0
        weekly_sum = 0.0
        monthly_sum = 0.0
        currency = "USD"
        next_page: str | None = None

        try:
            with httpx.Client(timeout=6.0) as client:
                for _ in range(5):
                    params: dict[str, Any] = {
                        "start_time": start_ts,
                        "bucket_width": "1d",
                        "limit": 31,
                    }
                    if next_page:
                        params["page"] = next_page
                    resp = client.get(f"{base}/organization/costs", headers=headers, params=params)
                    if resp.status_code != 200:
                        err_msg = f"HTTP {resp.status_code}: {resp.text[:150]}"
                        _LOG.warning("OpenAI /organization/costs returned %s", err_msg)
                        return {
                            "provider": "openai",
                            "supported": True,
                            "has_balance_api": True,
                            "status": "error",
                            "label": "OpenAI Organization",
                            "model": settings.openai_model,
                            "currency": "USD",
                            "error": err_msg,
                        }
                    payload = resp.json()
                    buckets = payload.get("data") if isinstance(payload, dict) else None
                    if isinstance(buckets, list):
                        for bucket in buckets:
                            if not isinstance(bucket, dict):
                                continue
                            b_start = bucket.get("start_time")
                            try:
                                b_date = datetime.fromtimestamp(int(b_start), tz=timezone.utc).date()
                            except (ValueError, TypeError, OSError):
                                continue
                            results = bucket.get("results")
                            if not isinstance(results, list):
                                continue
                            for item in results:
                                if not isinstance(item, dict):
                                    continue
                                amount = item.get("amount")
                                if not isinstance(amount, dict):
                                    continue
                                val = _to_float(amount.get("value"))
                                if val is None:
                                    continue
                                raw_curr = amount.get("currency")
                                if isinstance(raw_curr, str) and raw_curr.strip():
                                    currency = raw_curr.strip().upper()
                                if b_date == today:
                                    daily_sum += val
                                if week_start <= b_date <= today:
                                    weekly_sum += val
                                if month_start <= b_date <= today:
                                    monthly_sum += val
                    if isinstance(payload, dict) and payload.get("has_more") and payload.get("next_page"):
                        next_page = str(payload["next_page"])
                    else:
                        break
        except (httpx.HTTPError, OSError, ValueError) as exc:
            _LOG.debug("OpenAI /organization/costs request failed: %s", exc)
            return {
                "provider": "openai",
                "supported": True,
                "has_balance_api": True,
                "status": "error",
                "label": "OpenAI Organization",
                "model": settings.openai_model,
                "currency": "USD",
                "error": f"Failed to reach OpenAI Costs API: {exc}",
            }

        return {
            "provider": "openai",
            "supported": True,
            "has_balance_api": True,
            "status": "active",
            "label": "OpenAI Organization",
            "model": settings.openai_model,
            "currency": currency,
            "usage_daily": _round_opt(daily_sum),
            "usage_weekly": _round_opt(weekly_sum),
            "usage_monthly": _round_opt(monthly_sum),
            "note": "Org spend via OPENAI_ADMIN_KEY. OpenAI does not expose remaining credit balance via API.",
        }

    # Standard API key only: probe /models for key validity
    try:
        with httpx.Client(timeout=4.0) as client:
            resp = client.get(
                f"{base}/models",
                headers={"Authorization": f"Bearer {api_key}", "Accept": "application/json"},
            )
            if resp.status_code == 200:
                return {
                    "provider": "openai",
                    "supported": True,
                    "has_balance_api": False,
                    "status": "active",
                    "label": "OpenAI",
                    "model": settings.openai_model,
                    "currency": "USD",
                    "note": "Standard OpenAI keys cannot query billing. Set OPENAI_ADMIN_KEY in .env to track org spend.",
                }
            err_msg = f"HTTP {resp.status_code}: {resp.text[:150]}"
            _LOG.warning("OpenAI /models probe returned %s", err_msg)
            return {
                "provider": "openai",
                "supported": True,
                "has_balance_api": False,
                "status": "error",
                "label": "OpenAI (Invalid Key)" if resp.status_code in (401, 403) else "OpenAI (Error)",
                "model": settings.openai_model,
                "currency": "USD",
                "error": err_msg,
            }
    except (httpx.HTTPError, OSError, ValueError) as exc:
        _LOG.debug("OpenAI /models probe failed: %s", exc)
        return {
            "provider": "openai",
            "supported": True,
            "has_balance_api": False,
            "status": "error",
            "label": "OpenAI (Connection Error)",
            "model": settings.openai_model,
            "currency": "USD",
            "error": f"Failed to reach OpenAI API: {exc}",
        }


def _fetch_gemini_balance(settings: Settings) -> dict[str, Any]:
    """Verify Google AI Studio API key and connection status."""
    auth_mode = getattr(settings, "gemini_auth_mode", "api_key")
    if auth_mode == "gcloud":
        from agent.gcloud_auth import check_gcloud_status

        ok, detail = check_gcloud_status()
        return {
            "provider": "gemini",
            "supported": True,
            "has_balance_api": False,
            "status": "active" if ok else "error",
            "auth_mode": "gcloud",
            "label": "Google Cloud Vertex AI" if ok else "gcloud Error",
            "model": settings.gemini_model,
            "currency": "USD",
            "note": "Billed via Google Cloud Billing Console (no balance API)." if ok else None,
            "error": None if ok else (detail or "gcloud CLI not authenticated"),
        }

    api_key = os.getenv("GEMINI_API_KEY", "").strip() or os.getenv("GOOGLE_API_KEY", "").strip()
    if not api_key:
        return {
            "provider": "gemini",
            "supported": True,
            "has_balance_api": False,
            "status": "unconfigured",
            "auth_mode": "api_key",
            "label": "Google AI Studio",
            "model": settings.gemini_model,
            "currency": "USD",
            "error": "GEMINI_API_KEY is not set in environment or .env.",
        }

    base = (settings.gemini_base_url or "https://generativelanguage.googleapis.com").rstrip("/")
    probe_url = f"{base}/v1beta/models"
    try:
        with httpx.Client(timeout=4.0) as client:
            resp = client.get(probe_url, headers={"x-goog-api-key": api_key})
            if resp.status_code == 200:
                return {
                    "provider": "gemini",
                    "supported": True,
                    "has_balance_api": False,
                    "status": "active",
                    "auth_mode": "api_key",
                    "label": "Google AI Studio",
                    "model": settings.gemini_model,
                    "currency": "USD",
                    "note": "Google AI Studio does not expose a balance API. Check AI Studio or GCP Billing Console.",
                }
            err_msg = f"HTTP {resp.status_code}: {resp.text[:150]}"
            _LOG.warning("Google AI Studio probe returned %s", err_msg)
            return {
                "provider": "gemini",
                "supported": True,
                "has_balance_api": False,
                "status": "error",
                "auth_mode": "api_key",
                "label": "Google AI Studio (Invalid Key)",
                "model": settings.gemini_model,
                "currency": "USD",
                "error": err_msg,
            }
    except Exception as exc:
        _LOG.debug("Google AI Studio probe connection failed: %s", exc)
        return {
            "provider": "gemini",
            "supported": True,
            "has_balance_api": False,
            "status": "error",
            "auth_mode": "api_key",
            "label": "Google AI Studio (Connection Error)",
            "model": settings.gemini_model,
            "currency": "USD",
            "error": f"Failed to reach Google AI Studio: {exc}",
        }


def _fetch_vertex_balance(settings: Settings) -> dict[str, Any]:
    """Verify Google Cloud Vertex AI credentials status."""
    from agent.gcloud_auth import check_gcloud_status

    ok, detail = check_gcloud_status()
    return {
        "provider": "vertex",
        "supported": True,
        "has_balance_api": False,
        "status": "active" if ok else "error",
        "auth_mode": "gcloud",
        "label": "Vertex AI (gcloud)" if ok else "gcloud Error",
        "model": settings.vertex_model,
        "currency": "USD",
        "note": "Vertex AI is billed via Google Cloud Billing Console (no balance API)." if ok else None,
        "error": None if ok else (detail or "gcloud CLI not authenticated"),
    }
