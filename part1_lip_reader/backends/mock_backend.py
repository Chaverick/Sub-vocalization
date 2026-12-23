"""Deterministic offline mock backend for tests and camera/hotkey dry runs."""

from __future__ import annotations

import time
from typing import List, Optional

from ..recorder import RecordingResult
from .base import LipReadResult, LipReaderBackend


class MockLipReaderBackend(LipReaderBackend):
    """Returns a predictable transcription without calling external APIs."""

    name = "mock"

    def __init__(self, canned_text: str = "hello from silent lip reader") -> None:
        self.canned_text = canned_text

    def transcribe(
        self,
        recording: RecordingResult,
        context_hint: str = "",
        vsr_candidates: Optional[List[str]] = None,
    ) -> LipReadResult:
        t0 = time.monotonic()
        readable, reason = recording.is_readable()
        if not readable:
            return LipReadResult(
                readable=False,
                text="",
                backend=self.name,
                confidence=0.0,
                reason=reason,
                latency_s=time.monotonic() - t0,
            )
        text = vsr_candidates[0] if vsr_candidates else self.canned_text
        return LipReadResult(
            readable=True,
            text=text,
            backend=self.name,
            confidence=0.95,
            alternatives=[text],
            reason="ok",
            latency_s=time.monotonic() - t0,
        )
