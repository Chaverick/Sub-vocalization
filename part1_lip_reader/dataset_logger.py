"""Optional local session logger to build a personal silent-speech dataset.

Every time you record with `--save-dataset`, we keep the cropped videos + transcript
metadata under `data/sessions/<timestamp>/` so you can later fine-tune a personalized
lip reader or sync Part 1 clips with Part 2 RF neck captures.
"""

from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

from .backends.base import LipReadResult
from .recorder import RecordingResult


class SessionDatasetLogger:
    """Persists dual-view video, mouth-only video, and JSON metadata for a capture."""

    def __init__(self, root_dir: Path) -> None:
        self.root_dir = Path(root_dir)

    def save(self, recording: RecordingResult, result: LipReadResult) -> Path:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
        session_dir = self.root_dir / stamp
        session_dir.mkdir(parents=True, exist_ok=True)

        if recording.dual_view_video.exists():
            shutil.copy2(recording.dual_view_video, session_dir / "dual_view.mp4")
        if recording.mouth_video.exists():
            shutil.copy2(recording.mouth_video, session_dir / "mouth_only.mp4")

        metadata: Dict[str, Any] = {
            "timestamp_utc": stamp,
            "duration_s": round(recording.duration_s, 3),
            "fps": round(recording.fps, 2),
            "total_frames": recording.total_frames,
            "visible_frames": recording.visible_frames,
            "visible_ratio": round(recording.visible_ratio, 3),
            "avg_brightness": round(recording.avg_brightness, 2),
            "lip_motion_std": round(recording.lip_motion_std, 4),
            "backend": result.backend,
            "readable": result.readable,
            "text": result.text,
            "alternatives": result.alternatives,
            "confidence": result.confidence,
            "reason": result.reason,
            "latency_s": round(result.latency_s, 3),
        }
        (session_dir / "metadata.json").write_text(
            json.dumps(metadata, indent=2),
            encoding="utf-8",
        )
        return session_dir
