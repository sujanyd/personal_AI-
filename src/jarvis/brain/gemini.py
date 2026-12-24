"""The Google Gemini side of the brain: one streamed ``streamGenerateContent`` turn at a time.

The agent loop speaks one message format everywhere (text / image / tool_use / tool_result
blocks, the same shape the history, the tests and the Claude backend use). This module
translates that format to Gemini's ``contents`` / ``functionCall`` / ``functionResponse``
parts on the way out, and Gemini's streamed reply back into the same blocks on the way in.

Gemini attaches an opaque ``thoughtSignature`` to some parts (always to the first function
call of a step). It must be sent back unchanged or the next request fails, so each returned
block carries it in a ``signature`` key and :func:`to_contents` puts it back.

Plain REST over httpx (already a dependency) keeps this small and easy to fake in tests.
"""

from __future__ import annotations

import asyncio
import json
import logging
import random
import time
import uuid
from typing import Any

import httpx

from jarvis.brain.llm import LLMError, TextSink, Turn
from jarvis.config import Settings

log = logging.getLogger(__name__)

API_BASE = "https://generativelanguage.googleapis.com/v1beta"

# Gemini finish reasons that mean "the model would not answer", mapped to the agent's refusal
REFUSAL_REASONS = {
    "SAFETY",
    "RECITATION",
    "BLOCKLIST",
    "PROHIBITED_CONTENT",
    "SPII",
    "IMAGE_SAFETY",
    "LANGUAGE",
}
RETRY_STATUSES = {429, 500, 502, 503, 504}
BUSY_COOLDOWN_S = 60.0


def to_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Registry tool specs (name / description / input_schema) -> Gemini function declarations."""
    if not tools:
        return []
    return [
        {
            "functionDeclarations": [
                {
                    "name": t["name"],
                    "description": t.get("description", ""),
                    "parametersJsonSchema": t.get("input_schema") or {"type": "object"},
                }
                for t in tools
            ]
        }
    ]


def _get(block: Any, name: str, default: Any = None) -> Any:
    return block.get(name, default) if isinstance(block, dict) else getattr(block, name, default)


def to_contents(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Agent messages -> Gemini ``contents``. Unknown block types are skipped, never sent."""
    contents: list[dict[str, Any]] = []
    call_names: dict[str, str] = {}  # tool_use id -> tool name, for functionResponse
    for msg in messages:
        role = "model" if msg.get("role") == "assistant" else "user"
        raw = msg.get("content")
        blocks = [{"type": "text", "text": raw}] if isinstance(raw, str) else list(raw or [])
        parts: list[dict[str, Any]] = []
        for b in blocks:
            kind = _get(b, "type")
            part: dict[str, Any] | None = None
            if kind == "text":
                text = _get(b, "text", "")
                if text or _get(b, "signature"):
                    part = {"text": text}
            elif kind == "image":
                src = _get(b, "source", {}) or {}
                part = {"inlineData": {"mimeType": src.get("media_type"), "data": src.get("data")}}
            elif kind == "tool_use":
                call_id, name = str(_get(b, "id")), str(_get(b, "name"))
                call_names[call_id] = name
                args = _get(b, "input", {})
                part = {
                    "functionCall": {
                        "id": call_id,
                        "name": name,
                        "args": args if isinstance(args, dict) else {},
                    }
                }
            elif kind == "tool_result":
                call_id = str(_get(b, "tool_use_id"))
                content = _get(b, "content", "")
                if not isinstance(content, str):
                    content = json.dumps(content, default=str, ensure_ascii=False)
                key = "error" if _get(b, "is_error") else "result"
                part = {
                    "functionResponse": {
                        "id": call_id,
                        "name": call_names.get(call_id, "unknown"),
                        "response": {key: content},
                    }
                }
            if part is None:
                continue
            if sig := _get(b, "signature"):
                part["thoughtSignature"] = sig
            parts.append(part)
        if not parts:
            continue
        if contents and contents[-1]["role"] == role:  # Gemini wants alternating roles
            contents[-1]["parts"].extend(parts)
        else:
            contents.append({"role": role, "parts": parts})
    return contents


class _Accumulator:
    """Folds streamed response chunks into blocks, usage and a finish reason."""

    def __init__(self, on_text: TextSink | None, on_thinking: TextSink | None) -> None:
        self.on_text, self.on_thinking = on_text, on_thinking
        self.blocks: list[dict[str, Any]] = []
        self.finish: str | None = None
        self.blocked: str | None = None
        self.input_tokens = 0
        self.output_tokens = 0

    def feed(self, chunk: dict[str, Any]) -> None:
        if reason := (chunk.get("promptFeedback") or {}).get("blockReason"):
            self.blocked = reason
        if usage := chunk.get("usageMetadata"):
            self.input_tokens = usage.get("promptTokenCount", 0) or 0
            self.output_tokens = (usage.get("candidatesTokenCount", 0) or 0) + (
                usage.get("thoughtsTokenCount", 0) or 0
            )
        for cand in (chunk.get("candidates") or [])[:1]:
            for part in (cand.get("content") or {}).get("parts") or []:
                self._part(part)
            if cand.get("finishReason"):
                self.finish = cand["finishReason"]

    def _part(self, part: dict[str, Any]) -> None:
        sig = part.get("thoughtSignature")
        if part.get("thought"):  # a thought summary: shown in the HUD, never spoken
            if part.get("text") and self.on_thinking:
                self.on_thinking(part["text"])
            if sig:  # keep the signature on a block so it goes back to the model
                self.blocks.append({"type": "text", "text": "", "signature": sig})
            return
        if "functionCall" in part:
            fc = part["functionCall"] or {}
            args = fc.get("args") or {}
            if not isinstance(args, dict):
                args = {"__invalid_json__": str(args)[:200]}
            block: dict[str, Any] = {
                "type": "tool_use",
                "id": fc.get("id") or f"call_{uuid.uuid4().hex[:12]}",
                "name": str(fc.get("name", "")),
                "input": args,
            }
            if sig:
                block["signature"] = sig
            self.blocks.append(block)
            return
        text = part.get("text")
        if text is None and not sig:
            return
        if text and self.on_text:
            self.on_text(text)
        last = self.blocks[-1] if self.blocks else None
        if last and last["type"] == "text" and "signature" not in last:
            last["text"] += text or ""
            if sig:
                last["signature"] = sig
        else:
            new: dict[str, Any] = {"type": "text", "text": text or ""}
            if sig:
                new["signature"] = sig
            self.blocks.append(new)

    def turn(self) -> Turn:
        calls = [(b["id"], b["name"], b["input"]) for b in self.blocks if b["type"] == "tool_use"]
        text = "".join(b["text"] for b in self.blocks if b["type"] == "text")
        if self.blocked or self.finish in REFUSAL_REASONS:
            stop = "refusal"
        elif self.finish == "MAX_TOKENS":
            stop = "max_tokens"
        elif self.finish == "MALFORMED_FUNCTION_CALL":
            raise LLMError("Gemini produced a malformed tool call", recoverable=False)
        else:
            stop = "tool_use" if calls else "end_turn"
        return Turn(
            content=self.blocks,
            stop_reason=stop,
            input_tokens=self.input_tokens,
            output_tokens=self.output_tokens,
            tool_calls=calls,
            text=text,
        )


SKIP_SIGNATURE = "skip_thought_signature_validator"


def _resign(body: dict[str, Any]) -> dict[str, Any]:
    """A copy of ``body`` whose thought signatures are replaced with the skip marker."""
    out = json.loads(json.dumps(body))
    for content in out.get("contents", []):
        for part in content.get("parts", []):
            if "thoughtSignature" in part:
                part["thoughtSignature"] = SKIP_SIGNATURE
    return out


class GeminiLLM:
    def __init__(self, settings: Settings, client: httpx.AsyncClient | None = None) -> None:
        self.settings = settings
        self.name = settings.model
        self.client = client or httpx.AsyncClient(timeout=httpx.Timeout(120.0, connect=10.0))
        self.max_retries = 2
        self._busy_until: dict[str, float] = {}

    def _url(self, method: str, model: str | None = None) -> str:
        return f"{API_BASE}/models/{model or self.settings.model}:{method}"

    def _plan(self) -> list[str]:
        """Models to try, in order: the main one, then fallbacks, then the main one again."""
        main = self.settings.model
        fallbacks = [m for m in self.settings.fallback_models if m and m != main]
        order = [main, *fallbacks]
        # a model that was busy in the last minute goes to the back of the queue
        now = time.monotonic()
        order.sort(key=lambda m: self._busy_until.get(m, 0) > now)
        return [*order, *([order[0]] * self.max_retries)]

    def _headers(self) -> dict[str, str]:
        return {
            "x-goog-api-key": self.settings.google_api_key or "",
            "content-type": "application/json",
        }

    def _body(
        self, system: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> dict[str, Any]:
        gen: dict[str, Any] = {
            "maxOutputTokens": self.settings.max_tokens,
            "thinkingConfig": {"includeThoughts": True},
        }
        body: dict[str, Any] = {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": to_contents(messages),
            "generationConfig": gen,
        }
        if tools:
            body["tools"] = to_tools(tools)
        return body

    @staticmethod
    def _error(status: int, detail: str) -> LLMError:
        if status in (401, 403) or "API_KEY_INVALID" in detail or "API key not valid" in detail:
            return LLMError("Gemini rejected the API key", recoverable=True)
        if status == 429:
            return LLMError("Gemini rate limit reached", recoverable=True)
        if status == 400:
            return LLMError(f"Gemini rejected the request: {detail[:300]}", recoverable=False)
        if status == 404:
            return LLMError(f"Gemini model not found: {detail[:200]}", recoverable=False)
        return LLMError(f"Gemini API error {status}", recoverable=True)

    async def turn(
        self,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        on_text: TextSink | None = None,
        on_thinking: TextSink | None = None,
    ) -> Turn:
        body = self._body(system, messages, tools)
        plan = self._plan()
        tried: set[str] = set()
        for attempt, model in enumerate(plan):
            last = attempt == len(plan) - 1
            if model in tried:  # going round again: give a busy model a moment
                await asyncio.sleep(0.5 * 2 ** min(attempt, 4))
            # Thought signatures belong to the model that made them; another model would
            # reject them, so a fallback gets the documented "skip validation" marker.
            payload = body if model == self.settings.model else _resign(body)
            tried.add(model)
            acc = _Accumulator(on_text, on_thinking)
            try:
                async with self.client.stream(
                    "POST",
                    self._url("streamGenerateContent", model),
                    params={"alt": "sse"},
                    headers=self._headers(),
                    json=payload,
                ) as resp:
                    if resp.status_code >= 400:
                        detail = (await resp.aread()).decode(errors="replace")
                        if resp.status_code in RETRY_STATUSES:
                            self._busy_until[model] = time.monotonic() + BUSY_COOLDOWN_S
                        if resp.status_code in RETRY_STATUSES and not last:
                            delay = min(0.25 * (2**attempt) + random.uniform(0, 0.25), 2.0)
                            log.warning(
                                "%s answered %d; retrying with %s in %.2fs",
                                model,
                                resp.status_code,
                                plan[attempt + 1],
                                delay,
                            )
                            await asyncio.sleep(delay)
                            continue
                        raise self._error(resp.status_code, detail)
                    async for line in resp.aiter_lines():
                        if not line.startswith("data:"):
                            continue
                        data = line[5:].strip()
                        if not data or data == "[DONE]":
                            continue
                        try:
                            acc.feed(json.loads(data))
                        except json.JSONDecodeError as exc:
                            raise LLMError(
                                "Gemini sent an unreadable stream chunk", recoverable=False
                            ) from exc
                return acc.turn()
            except httpx.TransportError as exc:
                if not last and not acc.blocks:
                    continue
                raise LLMError("Can't reach Gemini (network)", recoverable=True) from exc
        raise LLMError("Gemini kept failing", recoverable=True)  # pragma: no cover

    async def complete_json(
        self, system: str, prompt: str, schema: dict[str, Any]
    ) -> dict[str, Any]:
        body = {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {
                "maxOutputTokens": self.settings.max_tokens,
                "responseMimeType": "application/json",
                "responseJsonSchema": schema,
            },
        }
        try:
            resp = await self.client.post(
                self._url("generateContent"), headers=self._headers(), json=body
            )
        except httpx.TransportError as exc:
            raise LLMError("Can't reach Gemini (network)", recoverable=False) from exc
        if resp.status_code >= 400:
            err = self._error(resp.status_code, resp.text)
            raise LLMError(str(err), recoverable=False)
        acc = _Accumulator(None, None)
        acc.feed(resp.json())
        turn = acc.turn()
        if turn.stop_reason == "refusal":
            raise LLMError("Gemini declined this request", recoverable=False)
        try:
            data: dict[str, Any] = json.loads(turn.text)
        except json.JSONDecodeError as exc:
            raise LLMError("Gemini returned malformed JSON", recoverable=False) from exc
        return data


async def verify_key(key: str, model: str, client: httpx.AsyncClient | None = None) -> str | None:
    """Ask Gemini about ``model`` with ``key``. Returns None if the key works, else a reason.

    Raises ``httpx.TransportError`` when Gemini can't be reached, so callers can tell
    "bad key" apart from "no network".
    """
    own = client is None
    client = client or httpx.AsyncClient(timeout=httpx.Timeout(15.0, connect=10.0))
    try:
        resp = await client.get(f"{API_BASE}/models/{model}", headers={"x-goog-api-key": key})
    finally:
        if own:
            await client.aclose()
    if resp.status_code == 200:
        return None
    if resp.status_code in (400, 401, 403):
        return "Google rejected this API key"
    if resp.status_code == 404:
        return f"the key works, but the model {model!r} was not found"
    return f"Google answered HTTP {resp.status_code}"
