"""The shared core of the two streaming parsers.

``parse_chat_stream`` (:mod:`agent.llm_base`) and ``parse_interactions_stream``
(:mod:`agent.gemini_client`) only translate the events of their protocol into
calls of :class:`StreamAccumulator`. Reading the stream and deciding what the
answer is happens here, so that both protocols get the same checks.
"""
from __future__ import annotations

import json
import threading
import time
import uuid
from collections.abc import Callable, Iterable, Iterator
from typing import Any

from agent.llm_base import (
    CompletionTruncatedError,
    RequestCancelled,
    StreamResponseError,
    _force_close_response,
    attach_thought_signature,
    check_moderation_rejection,
    extract_text_tool_calls,
    extract_think_tags,
    get_thought_signature,
    iter_lines_with_cancel,
    strip_encrypted_reasoning,
)

# Opening tag of a tool call written as text -> its closing tag.
_TOOL_TAGS = {
    "<function=": "</function>",
    "<tool_call>": "</tool_call>",
    "<tool_call ": "</tool_call>",
    "[TOOL_CALLS]": "[/TOOL_CALLS]",
    "<function_call>": "</function_call>",
    "<function_call ": "</function_call>",
}
_THINK_END = "</think>"


class StreamAccumulator:
    """Collects one streamed answer and decides at its end what it is."""

    def __init__(
        self,
        response: Any,
        *,
        provider_label: str,
        stop_event: threading.Event | None,
        stream_callback: Callable[[dict[str, Any]], None] | None,
    ) -> None:
        self.response = response
        self.provider_label = provider_label
        self.stop_event = stop_event
        self.stream_callback = stream_callback
        self.role = "assistant"
        self.content = ""
        self.reasoning_text = ""
        self.tool_calls: dict[Any, dict[str, Any]] = {}
        self.usage: dict[str, Any] | None = None
        self.finish_reason: str | None = None
        self.finish_time: float | None = None  # when the end of the answer was announced
        self.saw_done = False

    @property
    def has_output(self) -> bool:
        """Text or a tool call has arrived; asking again would repeat it."""
        return bool(self.content or self.tool_calls)

    def emit(self, event: dict[str, Any]) -> None:
        if self.stream_callback:
            self.stream_callback(event)

    def add_text(self, delta: str) -> None:
        self.content += delta
        self.emit({"type": "content", "delta": delta})

    def add_reasoning(self, delta: str) -> None:
        self.reasoning_text += delta
        self.emit({"type": "reasoning", "delta": delta})

    def emit_tool_call(
        self, call: dict[str, Any], index: int, name_delta: str, arguments_delta: str
    ) -> None:
        self.emit(
            {
                "type": "tool_call",
                "index": index,
                "id": call["id"],
                "name": call["function"]["name"],
                "name_delta": name_delta,
                "arguments_delta": arguments_delta,
            }
        )

    def announce_end(self) -> None:
        if self.finish_time is None:
            self.finish_time = time.monotonic()

    def raise_if_stopped(self) -> None:
        if self.stop_event and self.stop_event.is_set():
            _force_close_response(self.response)
            raise RequestCancelled(f"{self.provider_label} request cancelled.")

    def raise_lost(self, *other_output: Any) -> None:
        """The connection closed before the provider said that the answer ended.

        Retried only when nothing was streamed: a retry would repeat text or
        tool calls.
        """
        had_partial = bool(self.has_output or self.reasoning_text or any(other_output))
        message = f"{self.provider_label} stream ended before the completion marker" + (
            "; partial response preserved." if had_partial else "."
        )
        raise StreamResponseError(message, retryable=not had_partial)

    def finish(
        self,
        *,
        signature: str | None = None,
        tool_text: str = "",
        check_end: Callable[[], None] | None = None,
    ) -> dict[str, Any]:
        """Return the assistant message, or raise when the stream holds no answer.

        ``signature`` is the last thought signature, ``tool_text`` the tool call
        markup held back while streaming. ``check_end`` runs after the moderation
        check, for a protocol that reports how the answer ended.
        """
        self.raise_if_stopped()
        # <think> blocks and tool calls written as text, for providers without fields for them.
        content, reasoning = extract_think_tags(self.content, self.reasoning_text)
        if reasoning:
            self.reasoning_text = reasoning
        content, calls_in_content = extract_text_tool_calls(content)
        rest, calls_in_tool_text = extract_text_tool_calls(tool_text)
        if rest and not calls_in_tool_text:
            content = f"{content} {rest}".strip() if content else rest
        self.content = content
        if not self.tool_calls:
            self.tool_calls.update(enumerate(calls_in_tool_text + calls_in_content))

        check_moderation_rejection(
            provider_label=self.provider_label,
            finish_reason=self.finish_reason,
            content=self.content,
            tool_calls=self.tool_calls,
        )
        if check_end:
            check_end()

        finish_norm = str(self.finish_reason or "").strip().lower()
        if finish_norm in ("length", "max_tokens"):
            raise CompletionTruncatedError(
                f"{self.provider_label} completion was truncated (finish_reason={self.finish_reason!r}); "
                "token limit was reached before completion. Consider increasing 'llm.max_completion_tokens' "
                "in config.yaml or reducing 'reasoning_effort'.",
                partial_content=self.content,
                reasoning_text=self.reasoning_text,
                partial_tool_calls=list(self.tool_calls.values()),
                provider_label=self.provider_label,
                usage=self.usage,
            )

        # Reasoning models may answer with reasoning only. Its content stays
        # empty, so that the runner asks them to continue.
        if not self.content and not self.tool_calls and not (
            self.reasoning_text.strip()
            and (self.finish_reason is None or finish_norm in ("stop", "completed", "end_turn"))
        ):
            raise StreamResponseError(
                f"{self.provider_label} returned an empty completion "
                f"(finish_reason={self.finish_reason or 'unknown'!r}).",
                retryable=True,
            )

        message: dict[str, Any] = {"role": self.role, "content": self.content or None}
        if self.tool_calls:
            for call in self.tool_calls.values():
                if not call.get("id"):
                    call["id"] = f"call_{uuid.uuid4().hex[:8]}"
                attach_thought_signature(call, get_thought_signature(call) or signature)
            message["tool_calls"] = list(self.tool_calls.values())
        clean_reasoning = strip_encrypted_reasoning(self.reasoning_text)
        if clean_reasoning:
            message["reasoning"] = clean_reasoning
        return message


def iter_sse_events(
    response: Any,
    answer: StreamAccumulator,
    *,
    idle_timeout: float,
    named_events: bool = False,
) -> Iterator[tuple[str | None, Any]]:
    """Yield ``(event name, data)`` for every data line of a server-sent event stream.

    Ends at ``[DONE]``, when the connection closes, or shortly after the end of
    the answer was announced: the usage may still follow, at most a second
    later. ``named_events`` is the dialect of the Interactions API: ``event:``
    lines name the data that follows, empty data is ignored, and keep-alive
    lines do not count as activity.
    """
    event_name: str | None = None
    last_activity = time.monotonic()
    for raw_line in iter_lines_with_cancel(response, stop_event=answer.stop_event):
        answer.raise_if_stopped()
        now = time.monotonic()
        line = None
        if raw_line is not None:  # None: nothing arrived for a moment
            line = raw_line.decode("utf-8") if isinstance(raw_line, bytes) else raw_line
            if not line:
                event_name = None
                continue
            line = line.strip()
            if named_events and line.startswith("event:"):
                event_name = line[6:].strip()
                last_activity = now
                continue
            if not named_events:
                if not line:
                    continue
                last_activity = now
        if line is None or not line.startswith("data:"):
            if answer.finish_time is not None:
                if answer.usage is not None or now - answer.finish_time >= 1.0:
                    break
            elif idle_timeout > 0 and now - last_activity >= idle_timeout:
                _force_close_response(response)
                raise StreamResponseError(
                    f"{answer.provider_label} stream timed out after {idle_timeout:.0f}s of inactivity.",
                    retryable=not answer.has_output,
                )
            continue
        last_activity = now
        payload = line[5:].strip()
        if payload == "[DONE]":
            break
        if named_events and not payload:
            continue
        try:
            data = json.loads(payload)
        except json.JSONDecodeError as error:
            raise StreamResponseError(
                f"{answer.provider_label} returned malformed streaming JSON.", retryable=True
            ) from error
        yield event_name, data
    else:
        return
    answer.saw_done = True


class TagDemultiplexer:
    """Separates ``<think>`` blocks and tool calls written as text from streamed text.

    Text goes on to the accumulator, thoughts go to its reasoning, and tool call
    markup is kept in ``tool_text`` so that it never shows in the chat.
    """

    def __init__(self, answer: StreamAccumulator) -> None:
        self.answer = answer
        self.closing = ""  # the tag that ends the current thought or tool call
        self.held = ""  # the start of a tag that may continue in the next piece
        self.tool_text = ""

    def feed(self, text: str) -> None:
        text, self.held = self.held + text, ""
        while text:
            tags = (self.closing,) if self.closing else ("<think>", *_TOOL_TAGS)
            position, tag = min(((text.find(tag), tag) for tag in tags if tag in text), default=(0, ""))
            if not tag:
                text, self.held = _split_partial_tag(text, tags)
                self._deliver(text)
                return
            self._deliver(text[:position])
            text = text[position + len(tag):]
            if tag in ("<think>", _THINK_END):
                self.closing = "" if self.closing else _THINK_END
            else:
                self.tool_text += tag
                self.closing = "" if self.closing else _TOOL_TAGS[tag]

    def _deliver(self, text: str) -> None:
        if not text:
            return
        if not self.closing:
            self.answer.add_text(text)
        elif self.closing == _THINK_END:
            self.answer.add_reasoning(text)
        else:
            self.tool_text += text

    def flush(self) -> None:
        """Deliver what was held back: no further piece will complete it."""
        held, self.held = self.held, ""
        self._deliver(held)


def _split_partial_tag(text: str, tags: Iterable[str]) -> tuple[str, str]:
    """Split off an end of ``text`` that may be the start of one of ``tags``."""
    for tag in tags:
        for length in range(min(len(text), len(tag) - 1), 0, -1):
            if text.endswith(tag[:length]):
                return text[:-length], text[-length:]
    return text, ""
