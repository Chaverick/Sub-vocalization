"""OpenAI multimodal backend (GPT-6.3 Astra / GPT-5 vision) using high-FPS mouth grids.

Packs sampled frames from the recorded clip into timestamped 4x4 contact-sheet grids
(left-to-right, top-to-bottom) so the vision model inspects 12-16 FPS of crisp, zoomed
mouth motion in a single low-latency request without needing a multi-turn video_read loop.
"""

from __future__ import annotations

import base64
import math
import os
import time
from typing import List, Optional

import cv2
import numpy as np

from ..recorder import RecordingResult
from .base import LipReadResult, LipReaderBackend, build_lip_reading_prompt, parse_json_lip_result


def build_contact_sheets(
    frames_bgr: List[np.ndarray],
    source_fps: float,
    target_fps: int = 12,
    cols: int = 4,
    rows: int = 4,
    tile_size: int = 192,
    max_sheets: int = 6,
) -> List[bytes]:
    """Sample frames at `target_fps` and pack them into timestamped JPEG contact sheets."""
    if not frames_bgr:
        return []

    step = max(1, int(round(max(source_fps, 1.0) / max(target_fps, 1))))
    sampled_indices = list(range(0, len(frames_bgr), step))
    per_sheet = cols * rows
    max_frames = per_sheet * max_sheets
    if len(sampled_indices) > max_frames:
        # Uniformly subsample across the whole utterance so we never truncate the end
        sampled_indices = [
            sampled_indices[int(round(i * (len(sampled_indices) - 1) / (max_frames - 1)))]
            for i in range(max_frames)
        ]

    sheets: List[bytes] = []
    num_sheets = math.ceil(len(sampled_indices) / per_sheet)
    for s_idx in range(num_sheets):
        chunk = sampled_indices[s_idx * per_sheet : (s_idx + 1) * per_sheet]
        canvas = np.zeros((rows * tile_size, cols * tile_size, 3), dtype=np.uint8)
        for pos, frame_idx in enumerate(chunk):
            r = pos // cols
            c = pos % cols
            tile = cv2.resize(frames_bgr[frame_idx], (tile_size, tile_size), interpolation=cv2.INTER_AREA)
            ts = frame_idx / max(source_fps, 1.0)
            cv2.rectangle(tile, (0, 0), (88, 22), (0, 0, 0), -1)
            cv2.putText(
                tile,
                f"{ts:0.2f}s",
                (4, 16),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 255),
                1,
                cv2.LINE_AA,
            )
            y0, x0 = r * tile_size, c * tile_size
            canvas[y0 : y0 + tile_size, x0 : x0 + tile_size] = tile

        ok, encoded = cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        if ok:
            sheets.append(encoded.tobytes())
    return sheets


class OpenAILipReaderBackend(LipReaderBackend):
    """Lip-reading backend using OpenAI Responses/Chat Vision API (`gpt-6.3-astra`, etc.)."""

    def __init__(
        self,
        model: str = "gpt-6.3-astra",
        target_fps: int = 12,
        api_key: Optional[str] = None,
    ) -> None:
        self.model = model
        self.target_fps = max(1, min(int(target_fps), 24))
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        self.name = f"openai:{self.model}@{self.target_fps}fps"

        if not self.api_key:
            raise ValueError(
                "OPENAI_API_KEY is not set. Add it to your .env file or environment."
            )

        try:
            from openai import OpenAI  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "Install the OpenAI SDK first: pip install -e '.[openai]'"
            ) from exc

        self._client = OpenAI(api_key=self.api_key)

    def transcribe(
        self,
        recording: RecordingResult,
        context_hint: str = "",
        vsr_candidates: Optional[List[str]] = None,
    ) -> LipReadResult:
        t0 = time.monotonic()
        frames = recording.mouth_frames_bgr
        if not frames and recording.mouth_video.exists():
            frames = self._read_frames(recording.mouth_video)

        sheets = build_contact_sheets(
            frames_bgr=frames,
            source_fps=recording.fps,
            target_fps=self.target_fps,
        )
        if not sheets:
            return LipReadResult(
                readable=False,
                text="",
                backend=self.name,
                reason="no_frames_available",
                latency_s=time.monotonic() - t0,
            )

        base_prompt = build_lip_reading_prompt(
            context_hint=context_hint,
            vsr_candidates=vsr_candidates,
        )
        grid_note = (
            f"\nNOTE: You are given {len(sheets)} sequential 4x4 contact-sheet image(s) of the speaker's "
            f"zoomed lips sampled at ~{self.target_fps} FPS. Read tiles LEFT-TO-RIGHT, TOP-TO-BOTTOM "
            "following the timestamp printed in the top-left corner of each tile."
        )

        content_items: list = [{"type": "input_text", "text": base_prompt + grid_note}]
        for jpeg_bytes in sheets:
            b64 = base64.b64encode(jpeg_bytes).decode("ascii")
            content_items.append(
                {
                    "type": "input_image",
                    "image_url": f"data:image/jpeg;base64,{b64}",
                }
            )

        # Prefer OpenAI Responses API (native for gpt-6.3-astra); fall back to chat.completions
        raw_text = ""
        if hasattr(self._client, "responses"):
            resp = self._client.responses.create(
                model=self.model,
                input=[{"role": "user", "content": content_items}],
            )
            raw_text = getattr(resp, "output_text", "") or ""
        else:
            chat_content: list = [{"type": "text", "text": base_prompt + grid_note}]
            for jpeg_bytes in sheets:
                b64 = base64.b64encode(jpeg_bytes).decode("ascii")
                chat_content.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{b64}", "detail": "high"},
                    }
                )
            resp = self._client.chat.completions.create(
                model=self.model,
                temperature=0.1,
                messages=[{"role": "user", "content": chat_content}],
            )
            raw_text = resp.choices[0].message.content or ""

        latency = time.monotonic() - t0
        return parse_json_lip_result(raw_text, backend_name=self.name, latency_s=latency)

    @staticmethod
    def _read_frames(video_path) -> List[np.ndarray]:
        cap = cv2.VideoCapture(str(video_path))
        out: List[np.ndarray] = []
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                out.append(frame)
        finally:
            cap.release()
        return out
