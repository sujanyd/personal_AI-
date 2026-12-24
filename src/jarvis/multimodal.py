"""Multimodal input routing, attachment protection, and session state indicators."""

from __future__ import annotations

import uuid
from collections.abc import Awaitable, Callable
from enum import StrEnum

from pydantic import BaseModel, Field

from jarvis.security import SecurityManager

STTProvider = Callable[[bytes], Awaitable[str]]
TTSProvider = Callable[[str], Awaitable[bytes]]


class Modality(StrEnum):
    TEXT = "text"
    VOICE = "voice"
    IMAGE = "image"
    DOCUMENT = "document"
    PDF = "pdf"
    FILE = "file"
    SCREENSHOT = "screenshot"
    SCREEN_SHARE = "screen_share"


class Attachment(BaseModel):
    id: str = Field(default_factory=lambda: f"att-{uuid.uuid4().hex[:8]}")
    modality: Modality
    name: str
    mime_type: str = "application/octet-stream"
    path: str | None = None
    content_text: str | None = None
    data_b64: str | None = None
    sensitive: bool = False


class MultimodalRequest(BaseModel):
    text: str = ""
    voice_transcript: str | None = None
    attachments: list[Attachment] = Field(default_factory=list)
    conversation_id: str = "me"


class ProcessedMultimodal(BaseModel):
    combined_prompt: str
    modalities: list[Modality]
    permitted_attachments: list[Attachment]
    blocked_attachments: list[str]
    accessed_sources: list[str]
    recommended_capability: str


class MultimodalSessionState(BaseModel):
    recording: bool = False
    screen_sharing: bool = False
    accessed_sources: list[str] = Field(default_factory=list)

    def stop_all(self) -> None:
        """Immediately stop recording and screen-sharing access."""
        self.recording = False
        self.screen_sharing = False


class MultimodalRouter:
    def __init__(
        self,
        *,
        stt: STTProvider | None = None,
        tts: TTSProvider | None = None,
    ) -> None:
        self.stt = stt
        self.tts = tts
        self.state = MultimodalSessionState()

    def process(
        self,
        req: MultimodalRequest,
        *,
        agent_id: str = "coordinator",
        security: SecurityManager | None = None,
    ) -> ProcessedMultimodal:
        parts: list[str] = []
        modalities: list[Modality] = []
        if req.voice_transcript and req.voice_transcript.strip():
            parts.append(req.voice_transcript.strip())
            modalities.append(Modality.VOICE)
        if req.text.strip():
            parts.append(req.text.strip())
            modalities.append(Modality.TEXT)

        permitted: list[Attachment] = []
        blocked: list[str] = []
        sources: list[str] = []

        for att in req.attachments:
            if att.sensitive and security is not None:
                ok = security.authorize(
                    agent_id=agent_id,
                    tool_name="read_file",
                    risk="confirm",
                    resource=att.path or att.name,
                )
                if not ok:
                    blocked.append(att.name)
                    continue
            permitted.append(att)
            modalities.append(att.modality)
            src = att.path or att.name
            sources.append(src)
            if att.content_text:
                parts.append(f"[{att.modality.value}:{att.name}] {att.content_text[:500]}")
            else:
                parts.append(f"[attached {att.modality.value}: {att.name}]")

        self.state.accessed_sources = list(dict.fromkeys(self.state.accessed_sources + sources))

        cap = "planning"
        if any(
            m in {Modality.IMAGE, Modality.SCREENSHOT, Modality.SCREEN_SHARE} for m in modalities
        ):
            cap = "vision"
        elif any(m in {Modality.PDF, Modality.DOCUMENT} for m in modalities):
            cap = "research"
        elif Modality.FILE in modalities:
            cap = "file_management"

        return ProcessedMultimodal(
            combined_prompt="\n".join(parts),
            modalities=list(dict.fromkeys(modalities)),
            permitted_attachments=permitted,
            blocked_attachments=blocked,
            accessed_sources=sources,
            recommended_capability=cap,
        )
