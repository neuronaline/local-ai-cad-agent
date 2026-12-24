"""Google Cloud Vertex AI adapter using terminal-based gcloud authentication.

Connects to Vertex AI's official OpenAI-compatible endpoint:
https://{location}-aiplatform.googleapis.com/v1beta1/projects/{project}/locations/{location}/endpoints/openapi/chat/completions

Uses OAuth2 access tokens obtained via ``gcloud auth print-access-token``
and managed by :class:`agent.gcloud_auth.GCloudAuthManager`.
"""
from __future__ import annotations

import logging
from typing import Any

from agent.gcloud_auth import gcloud_auth
from agent.llm_base import (
    ChatCompletionsClient,
    LLMHTTPError,
    RequestCancelled,
    _response_text,
    is_continuation_messages,
    post_with_cancel,
    sleep_with_cancel,
)
from agent.settings import Settings

_LOG = logging.getLogger(__name__)

DEFAULT_LOCATION = "us-central1"
DEFAULT_MODEL = "gemini-3.8-flash"


class VertexClient(ChatCompletionsClient):
    """Google Cloud Vertex AI client using gcloud terminal authentication."""

    requires_api_key = False
    # Vertex AI's OpenAPI ChatCompletions schema rejects top-level
    # ``reasoning*`` fields on assistant turns; reasoning state travels via
    # ``tool_calls[].extra_content.google.thought_signature`` instead, which
    # ``sanitize_assistant_message`` always populates.
    preserve_reasoning = False

    def __init__(self, settings: Settings, *, provider_name: str | None = None) -> None:
        super().__init__(settings, provider_label="Google Cloud Vertex AI (gcloud)")
        self._provider = (provider_name or settings.llm_provider).strip().lower()

    @property
    def _use_gemini_config(self) -> bool:
        return self._provider in ("gemini", "google")

    def _resolved_project(self) -> str:
        if self._use_gemini_config:
            configured = self.settings.gemini_project_id or self.settings.vertex_project_id
        else:
            configured = self.settings.vertex_project_id or self.settings.gemini_project_id
        return gcloud_auth.get_project(configured)

    def _resolved_location(self) -> str:
        if self._use_gemini_config:
            configured = self.settings.gemini_location or self.settings.vertex_location
        else:
            configured = self.settings.vertex_location or self.settings.gemini_location
        model_lower = self.model.lower()
        if "gemini-3" in model_lower or "gemini-4" in model_lower:
            # Vertex AI provisions Gemini 3+ preview/frontier models exclusively on the 'global' endpoint.
            if configured and configured.lower() != "us-central1":
                return gcloud_auth.get_location(configured)
            return "global"
        return gcloud_auth.get_location(configured or DEFAULT_LOCATION)

    def _api_key(self) -> str:
        return gcloud_auth.get_access_token()

    def _endpoint(self, location_override: str | None = None) -> str:
        project = self._resolved_project()
        location = (location_override or self._resolved_location()).strip()
        host = (
            "aiplatform.googleapis.com"
            if location.lower() == "global"
            else f"{location}-aiplatform.googleapis.com"
        )
        return (
            f"https://{host}/v1beta1/"
            f"projects/{project}/locations/{location}/endpoints/openapi/chat/completions"
        )

    def _build_headers(self, api_key: str) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
        }

    def _normalize_model_name(self, model: str) -> str:
        name = model.strip() if model else DEFAULT_MODEL
        if name.startswith("models/"):
            name = name[7:]
        # Vertex AI OpenAPI endpoint expects <publisher>/<model>, e.g. 'google/gemini-3.8-flash'
        if "/" not in name:
            return f"google/{name}"
        return name

    @property
    def model(self) -> str:
        # Not ``settings.llm_model``: as the fallback client, ``llm_provider``
        # names the primary provider, not Vertex.
        if self._use_gemini_config:
            raw_model = self.settings.gemini_model
        else:
            raw_model = self.settings.vertex_model
        return self._normalize_model_name(raw_model or DEFAULT_MODEL)

    def _build_payload(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
    ) -> dict[str, Any]:
        wire_messages = self.sanitize_messages(messages)

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": wire_messages,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if tools:
            payload["tools"] = tools

        max_tokens = self.settings.llm_max_completion_tokens
        if max_tokens:
            # Vertex AI OpenAPI enforces maxOutputTokens < 65536. Clamp to 65535 to
            # prevent 400 INVALID_ARGUMENT when 65536 is configured.
            payload["max_tokens"] = min(max_tokens, 65535)

        effort = (
            self.settings.gemini_reasoning_effort
            if self._use_gemini_config
            else self.settings.vertex_reasoning_effort
        )
        model_lower = self.model.lower()
        is_gemini_2 = "2.5" in model_lower or "gemini-2" in model_lower
        effort_raw = (effort or "").lower().strip()
        eff = effort_raw if effort_raw else ("minimal" if "flash" in model_lower else "low")
        if is_continuation_messages(messages) and eff != "none":
            eff = "minimal" if "flash" in model_lower else "low"
        thinking_config: dict[str, Any] = {"include_thoughts": eff != "none"}
        if eff != "none":
            if not is_gemini_2:
                level_map = {
                    "minimal": "LOW",
                    "low": "LOW",
                    "medium": "MEDIUM",
                    "high": "HIGH",
                    "xhigh": "HIGH",
                    "max": "HIGH",
                }
                level = level_map.get(eff, "LOW")
                thinking_config["thinking_level"] = level
            else:
                budget_map = {
                    "minimal": 1024,
                    "low": 2048,
                    "medium": 4096,
                    "high": 6144,
                    "xhigh": 8192,
                    "max": 8192,
                }
                thinking_config["thinking_budget"] = budget_map.get(eff, 2048)
        elif eff == "none":
            if not is_gemini_2:
                thinking_config["thinking_level"] = "LOW"
            elif "pro" not in model_lower:
                thinking_config["thinking_budget"] = 0
        payload["extra_body"] = {"google": {"thinking_config": thinking_config}}

        return payload

    def _post(self, payload: dict[str, Any], headers: dict[str, str]) -> Any:
        timeout = self._timeout_seconds()
        # Always inject current access token dynamically for each attempt
        current_token = self._api_key()
        active_headers = {**headers, "Authorization": f"Bearer {current_token}"}
        endpoint_url = self._endpoint()
        try:
            response = post_with_cancel(
                connection=self._connection,
                url=endpoint_url,
                payload=payload,
                headers=active_headers,
                timeout_seconds=timeout,
                stop_event=self.stop_event,
            )
        except Exception as err:
            if "401" in str(err):
                gcloud_auth.invalidate_token(current_token)
            raise

        # Check for expired/invalid token response (401 Unauthorized)
        if getattr(response, "status_code", None) == 401:
            try:
                response.close()
            except Exception:
                pass
            response = None
            gcloud_auth.invalidate_token(current_token)
            for auth_attempt in range(1, 3):
                if self.stop_event and self.stop_event.is_set():
                    raise RequestCancelled("LLM request cancelled.")
                # Brief backoff for token issuance and Google Cloud edge API gateway propagation
                backoff = 0.5 * auth_attempt
                sleep_with_cancel(backoff, self.stop_event)
                if self.stop_event and self.stop_event.is_set():
                    raise RequestCancelled("LLM request cancelled.")
                fresh_token: str | None = None
                try:
                    fresh_token = gcloud_auth.get_access_token(force_refresh=True)
                    active_headers = {**headers, "Authorization": f"Bearer {fresh_token}"}
                    response = post_with_cancel(
                        connection=self._connection,
                        url=endpoint_url,
                        payload=payload,
                        headers=active_headers,
                        timeout_seconds=timeout,
                        stop_event=self.stop_event,
                    )
                    if getattr(response, "status_code", None) != 401:
                        break
                    try:
                        response.close()
                    except Exception:
                        pass
                    gcloud_auth.invalidate_token(fresh_token)
                except RequestCancelled:
                    raise
                except Exception as err:
                    gcloud_auth.invalidate_token(fresh_token)
                    _LOG.debug("Auth recovery attempt %d failed: %s", auth_attempt, err)
                    if auth_attempt == 2 and response is None:
                        raise

            if getattr(response, "status_code", None) == 401:
                body = _response_text(response)[:500]
                try:
                    response.close()
                except Exception:
                    pass
                project = self._resolved_project()
                err_detail = f": {body}" if body else ""
                raise LLMHTTPError(
                    self._provider_label,
                    401,
                    f"Vertex AI authentication failed for project '{project}'{err_detail}. "
                    "Please verify your credentials using 'gcloud auth login' and check project permissions.",
                )

        # Many Gemini 3+ preview/frontier models on Vertex AI are provisioned exclusively
        # on the 'global' endpoint. If a regional endpoint returns 404 NOT_FOUND,
        # transparently retry against locations/global.
        if (
            getattr(response, "status_code", None) == 404
            and self._resolved_location().lower() != "global"
            and not (self.stop_event and self.stop_event.is_set())
        ):
            try:
                response.close()
            except Exception:
                pass
            response = post_with_cancel(
                connection=self._connection,
                url=self._endpoint(location_override="global"),
                payload=payload,
                headers=active_headers,
                timeout_seconds=timeout,
                stop_event=self.stop_event,
            )
        return response

