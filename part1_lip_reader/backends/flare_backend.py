"""Adapter for specialized open-source VSR models (FLARE / USR 2.0 / Auto-AVSR)
optionally paired with a frontier LLM rescorer (Gemini or OpenAI).

This implements the exact December 2026 ensemble architecture that pushed real-world
word accuracy from 8.2% (VLM alone) and 60.9% (FLARE alone) to 71.7% (VSR + LLM).

Usage:
  Set `LIPREAD_FLARE_CMD` to a shell command template containing `{mouth_video}` and/or
  `{dual_video}`, e.g.:
      LIPREAD_FLARE_CMD="python /path/to/FLARE/infer.py --video {mouth_video}"
  And optionally set `LIPREAD_RESCORER_BACKEND=gemini` (or `openai`) so the LLM
  rescores the VSR hypothesis while visually verifying the mouth video!
"""

from __future__ import annotations

import shlex
import subprocess
import time
from typing import List, Optional

from ..recorder import RecordingResult
from .base import LipReadResult, LipReaderBackend


class LocalVSRBackend(LipReaderBackend):
    """Runs an external local VSR command (FLARE / USR 2.0 / Auto-AVSR) + optional LLM rescoring."""

    def __init__(
        self,
        command_template: str,
        rescorer: Optional[LipReaderBackend] = None,
        timeout_s: float = 60.0,
    ) -> None:
        if not command_template.strip():
            raise ValueError(
                "Local VSR backend requires --flare-cmd or LIPREAD_FLARE_CMD "
                "(e.g. 'python /path/to/FLARE/infer.py --video {mouth_video}')."
            )
        self.command_template = command_template
        self.rescorer = rescorer
        self.timeout_s = timeout_s
        self.name = f"vsr+rescorer({rescorer.name})" if rescorer else "local_vsr"

    def transcribe(
        self,
        recording: RecordingResult,
        context_hint: str = "",
        vsr_candidates: Optional[List[str]] = None,
    ) -> LipReadResult:
        t0 = time.monotonic()
        rendered = self.command_template.format(
            mouth_video=str(recording.mouth_video),
            dual_video=str(recording.dual_view_video),
        )
        proc = subprocess.run(
            shlex.split(rendered),
            capture_output=True,
            text=True,
            timeout=self.timeout_s,
            check=False,
        )
        if proc.returncode != 0:
            return LipReadResult(
                readable=False,
                text="",
                backend=self.name,
                reason=f"local_vsr_error: {proc.stderr.strip() or proc.stdout.strip()}",
                latency_s=time.monotonic() - t0,
            )

        # Support multi-line n-best output from the VSR script
        lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
        if not lines:
            return LipReadResult(
                readable=False,
                text="",
                backend=self.name,
                reason="local_vsr_empty_output",
                latency_s=time.monotonic() - t0,
            )

        all_candidates = list(vsr_candidates or []) + lines

        if self.rescorer is not None:
            rescored = self.rescorer.transcribe(
                recording=recording,
                context_hint=context_hint,
                vsr_candidates=all_candidates,
            )
            rescored.backend = self.name
            rescored.latency_s = time.monotonic() - t0
            return rescored

        return LipReadResult(
            readable=True,
            text=lines[0],
            backend=self.name,
            confidence=0.75,
            alternatives=lines[1:5],
            reason="ok",
            latency_s=time.monotonic() - t0,
            raw_response=proc.stdout,
        )
