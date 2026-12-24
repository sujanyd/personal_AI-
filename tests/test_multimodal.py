"""Tests for multimodal input routing, sensitive file protection, and session controls."""

from __future__ import annotations

from jarvis.multimodal import Attachment, Modality, MultimodalRequest, MultimodalRouter
from jarvis.security import SecurityManager


def test_voice_plus_document_routing_and_sensitive_protection(tmp_path):
    sec = SecurityManager(tmp_path / "mm_sec.db")
    router = MultimodalRouter()

    req = MultimodalRequest(
        voice_transcript="Summarize this architecture PDF and check the secret config",
        attachments=[
            Attachment(
                modality=Modality.PDF,
                name="arch.pdf",
                path="docs/arch.pdf",
                content_text="System uses event bus.",
                sensitive=False,
            ),
            Attachment(
                modality=Modality.FILE,
                name=".env",
                path=".env",
                content_text="GOOGLE_API_KEY=secret",
                sensitive=True,
            ),
        ],
    )

    out = router.process(req, agent_id="builtin-researcher", security=sec)
    assert Modality.VOICE in out.modalities
    assert Modality.PDF in out.modalities
    assert out.recommended_capability == "research"
    assert "docs/arch.pdf" in out.accessed_sources
    assert ".env" in out.blocked_attachments
    assert len(out.permitted_attachments) == 1
    assert "Summarize this architecture PDF" in out.combined_prompt
    sec.close()


def test_recording_and_screen_share_stop_immediately():
    router = MultimodalRouter()
    router.state.recording = True
    router.state.screen_sharing = True
    router.state.stop_all()
    assert router.state.recording is False
    assert router.state.screen_sharing is False
