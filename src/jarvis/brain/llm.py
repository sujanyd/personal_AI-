"""The LLM interface, plus the Claude backend: one streamed Messages API turn at a time.

The Google Gemini backend (the default) lives in ``brain/gemini.py``.

The agent loop (``brain/agent.py``) owns the conversation and the tool calls, because it needs
a human approval gate in the middle of the loop. This module only knows how to send one turn,
stream text/thinking back as it arrives, and report usage.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol, cast

import anthropic

from jarvis.config import Settings

log = logging.getLogger(__name__)

TextSink = Callable[[str], None]


class LLMError(RuntimeError):
    """A failure talking to the model. ``recoverable`` means offline mode can take over."""

    def __init__(self, message: str, *, recoverable: bool) -> None:
        super().__init__(message)
        self.recoverable = recoverable


@dataclass(slots=True)
class Turn:
    content: list[Any]  # blocks to append verbatim as the assistant message
    stop_reason: str | None
    input_tokens: int = 0
    output_tokens: int = 0
    tool_calls: list[tuple[str, str, dict[str, Any]]] = field(
        default_factory=list
    )  # id, name, input
    text: str = ""


class LLM(Protocol):
    name: str

    async def turn(
        self,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        on_text: TextSink | None = None,
        on_thinking: TextSink | None = None,
    ) -> Turn: ...

    async def complete_json(
        self, system: str, prompt: str, schema: dict[str, Any]
    ) -> dict[str, Any]: ...


def _attr(block: Any, name: str, default: Any = None) -> Any:
    return block.get(name, default) if isinstance(block, dict) else getattr(block, name, default)


def summarize_blocks(content: list[Any]) -> tuple[str, list[tuple[str, str, dict[str, Any]]]]:
    text_parts, calls = [], []
    for block in content:
        kind = _attr(block, "type")
        if kind == "text":
            text_parts.append(_attr(block, "text", ""))
        elif kind == "tool_use":
            raw = _attr(block, "input", {}) or {}
            if isinstance(raw, str):  # defensive: never trust a serialized input blindly
                try:
                    raw = json.loads(raw)
                except json.JSONDecodeError:
                    raw = {"__invalid_json__": raw}
            calls.append((_attr(block, "id"), _attr(block, "name"), raw))
    return "".join(text_parts), calls


class ClaudeLLM:
    def __init__(self, settings: Settings, client: anthropic.AsyncAnthropic | None = None) -> None:
        self.settings = settings
        self.name = settings.model
        self.client = client or anthropic.AsyncAnthropic(
            api_key=settings.anthropic_api_key, max_retries=2
        )

    def _params(
        self, system: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> dict[str, Any]:
        params: dict[str, Any] = {
            "model": self.settings.model,
            "max_tokens": self.settings.max_tokens,
            "system": [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            "messages": messages,
            "thinking": {"type": "adaptive", "display": "summarized"},
            "output_config": {"effort": self.settings.effort},
        }
        if tools:
            params["tools"] = tools
        return params

    def _stream(self, params: dict[str, Any]) -> Any:
        if self.settings.use_fallbacks:
            return self.client.beta.messages.stream(
                betas=["server-side-fallback-2026-07-01"], fallbacks="default", **params
            )
        return self.client.messages.stream(**params)

    async def turn(
        self,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        on_text: TextSink | None = None,
        on_thinking: TextSink | None = None,
    ) -> Turn:
        try:
            async with self._stream(self._params(system, messages, tools)) as stream:
                async for event in stream:
                    if event.type != "content_block_delta":
                        continue
                    delta = event.delta
                    if delta.type == "text_delta" and on_text:
                        on_text(delta.text)
                    elif delta.type == "thinking_delta" and on_thinking:
                        on_thinking(delta.thinking)
                message = await stream.get_final_message()
        except anthropic.AuthenticationError as exc:
            raise LLMError("Claude rejected the API key", recoverable=True) from exc
        except anthropic.RateLimitError as exc:
            raise LLMError("Claude rate limit reached", recoverable=True) from exc
        except anthropic.BadRequestError as exc:
            raise LLMError(
                f"Claude rejected the request: {exc.message}", recoverable=False
            ) from exc
        except anthropic.APIStatusError as exc:
            raise LLMError(f"Claude API error {exc.status_code}", recoverable=True) from exc
        except anthropic.APIConnectionError as exc:
            raise LLMError("Can't reach Claude (network)", recoverable=True) from exc
        except ValueError as exc:  # eager input streaming: unparseable tool JSON
            raise LLMError(
                f"Malformed tool input from the model: {exc}", recoverable=False
            ) from exc

        text, calls = summarize_blocks(message.content)
        usage = message.usage
        return Turn(
            content=list(message.content),
            stop_reason=message.stop_reason,
            input_tokens=(usage.input_tokens or 0) + (usage.cache_read_input_tokens or 0),
            output_tokens=usage.output_tokens or 0,
            tool_calls=calls,
            text=text,
        )

    async def complete_json(
        self, system: str, prompt: str, schema: dict[str, Any]
    ) -> dict[str, Any]:
        try:
            async with self.client.messages.stream(
                model=self.settings.model,
                max_tokens=self.settings.max_tokens,
                system=system,
                messages=[{"role": "user", "content": prompt}],
                output_config=cast(
                    Any,
                    {
                        "effort": self.settings.effort,
                        "format": {"type": "json_schema", "schema": schema},
                    },
                ),
            ) as stream:
                message = await stream.get_final_message()
        except anthropic.APIError as exc:
            raise LLMError(f"Claude call failed: {exc}", recoverable=False) from exc
        if message.stop_reason == "refusal":
            raise LLMError("Claude declined this request", recoverable=False)
        text = next((b.text for b in message.content if b.type == "text"), "")
        try:
            data: dict[str, Any] = json.loads(text)
        except json.JSONDecodeError as exc:
            raise LLMError("Claude returned malformed JSON", recoverable=False) from exc
        return data


def make_llm(settings: Settings) -> LLM:
    """Build the online brain chosen by ``JARVIS_PROVIDER`` (default: Google Gemini)."""
    if settings.provider == "claude":
        return ClaudeLLM(settings)
    from jarvis.brain.gemini import GeminiLLM  # local import: gemini.py imports this module

    return GeminiLLM(settings)
