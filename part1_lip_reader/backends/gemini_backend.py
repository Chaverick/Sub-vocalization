"""Google Gemini API backend using custom high-FPS VideoMetadata sampling.

Key insight: Gemini defaults to 1 FPS on video inputs, which misses ~90% of lip shapes.
We explicitly pass `types.VideoMetadata(fps=target_fps)` (default 15 FPS) along with
our Dual-View [Full Face | 2x Zoomed Mouth] MP4 clip.
"""

from __future__ import annotations

import os
import time
from typing import List, Optional

from ..recorder import RecordingResult
from .base import LipReadResult, LipReaderBackend, build_lip_reading_prompt, parse_json_lip_result


class GeminiLipReaderBackend(LipReaderBackend):
    """Lip-reading backend powered by Google Gemini (`google-genai` SDK)."""

    def __init__(
        self,
        model: str = "gemini-3-flash-preview",
        target_fps: int = 15,
        api_key: Optional[str] = None,
    ) -> None:
        self.model = model
        self.target_fps = max(1, min(int(target_fps), 30))
        self.api_key = api_key or os.getenv("GEMINI_API_KEY")
        self.name = f"gemini:{self.model}@{self.target_fps}fps"

        if not self.api_key:
            raise ValueError(
                "GEMINI_API_KEY is not set. Add it to your .env file or environment."
            )

        try:
            from google import genai  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "Install the Gemini SDK first: pip install -e '.[gemini]'"
            ) from exc

        self._client = genai.Client(api_key=self.api_key)

    def transcribe(
        self,
        recording: RecordingResult,
        context_hint: str = "",
        vsr_candidates: Optional[List[str]] = None,
    ) -> LipReadResult:
        from google.genai import types  # type: ignore

        t0 = time.monotonic()
        video_bytes = recording.dual_view_video.read_bytes()
        prompt = build_lip_reading_prompt(
            context_hint=context_hint,
            vsr_candidates=vsr_candidates,
        )

        # Inline bytes work up to 20 MB (a 15s 512x256 MP4 is typically < 1.5 MB)
        video_part = types.Part(
            inline_data=types.Blob(data=video_bytes, mime_type="video/mp4"),
            video_metadata=types.VideoMetadata(fps=self.target_fps),
        )

        response = self._client.models.generate_content(
            model=self.model,
            contents=types.Content(
                parts=[
                    video_part,
                    types.Part(text=prompt),
                ]
            ),
            config=types.GenerateContentConfig(
                temperature=0.1,
                response_mime_type="application/json",
            ),
        )

        latency = time.monotonic() - t0
        raw_text = getattr(response, "text", "") or ""
        return parse_json_lip_result(raw_text, backend_name=self.name, latency_s=latency)
