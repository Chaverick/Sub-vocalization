"""Webcam capture, live HUD overlay, and video-file preprocessor for Part 1."""

from __future__ import annotations

import tempfile
import threading
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np

from .lip_guard import LipFrameStatus, LipGuard


@dataclass
class RecordingResult:
    """Artifacts & visibility diagnostics from a recorded or loaded silent-speech clip."""

    dual_view_video: Path
    mouth_video: Path
    mouth_frames_bgr: List[np.ndarray] = field(default_factory=list)
    duration_s: float = 0.0
    fps: float = 25.0
    total_frames: int = 0
    visible_frames: int = 0
    avg_brightness: float = 0.0
    lip_motion_std: float = 0.0
    dominant_failure_reason: str = "ok"

    @property
    def visible_ratio(self) -> float:
        if self.total_frames == 0:
            return 0.0
        return self.visible_frames / self.total_frames

    def is_readable(self, min_visible_ratio: float = 0.40) -> tuple[bool, str]:
        if self.total_frames < 5:
            return False, "Recording too short — hold/toggle a bit longer while mouthing words."
        if self.visible_ratio < min_visible_ratio:
            pct = int(round(self.visible_ratio * 100))
            reason_map = {
                "no_face": "couldn't see your face/lips",
                "lips_out_of_frame": "your lips were out of frame",
                "head_turned": "your head was turned away from the camera",
                "low_light": "lighting on your mouth was too dark",
                "mouth_occluded": "your mouth appeared covered/occluded",
            }
            detail = reason_map.get(self.dominant_failure_reason, "lips were not clearly visible")
            return False, f"Can't read your lips ({pct}% visible — {detail})."
        return True, "ok"


def _write_mp4(frames: List[np.ndarray], out_path: Path, fps: float) -> Path:
    if not frames:
        raise ValueError("Cannot write MP4 with zero frames.")
    h, w = frames[0].shape[:2]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, max(fps, 1.0), (w, h))
    try:
        for frame in frames:
            writer.write(frame)
    finally:
        writer.release()
    return out_path


def analyze_video_file(
    video_path: Path,
    lip_guard: LipGuard,
    out_dir: Optional[Path] = None,
) -> RecordingResult:
    """Run LipGuard and Dual-View extraction over an existing MP4/MOV/AVI file."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video file: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    dual_frames: List[np.ndarray] = []
    mouth_frames: List[np.ndarray] = []
    statuses: List[LipFrameStatus] = []

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            status = lip_guard.analyze_frame(frame)
            statuses.append(status)
            dual_frames.append(lip_guard.extract_dual_view_frame(frame, status))
            mouth_frames.append(lip_guard.extract_mouth_crop(frame, status, size=256))
    finally:
        cap.release()

    return _finalize_recording(
        dual_frames=dual_frames,
        mouth_frames=mouth_frames,
        statuses=statuses,
        fps=fps,
        out_dir=out_dir,
    )


def _finalize_recording(
    dual_frames: List[np.ndarray],
    mouth_frames: List[np.ndarray],
    statuses: List[LipFrameStatus],
    fps: float,
    out_dir: Optional[Path] = None,
) -> RecordingResult:
    target_dir = out_dir or Path(tempfile.mkdtemp(prefix="lipread_"))
    dual_path = target_dir / "dual_view.mp4"
    mouth_path = target_dir / "mouth_only.mp4"

    if dual_frames:
        _write_mp4(dual_frames, dual_path, fps)
        _write_mp4(mouth_frames, mouth_path, fps)

    visible_frames = sum(1 for s in statuses if s.lips_visible)
    brightness_vals = [s.mouth_brightness for s in statuses if s.face_detected]
    open_ratios = [s.mouth_open_ratio for s in statuses if s.lips_visible]
    failure_reasons = Counter(s.reason for s in statuses if not s.lips_visible)
    dominant_failure = failure_reasons.most_common(1)[0][0] if failure_reasons else "ok"

    return RecordingResult(
        dual_view_video=dual_path,
        mouth_video=mouth_path,
        mouth_frames_bgr=mouth_frames,
        duration_s=(len(statuses) / max(fps, 1.0)),
        fps=fps,
        total_frames=len(statuses),
        visible_frames=visible_frames,
        avg_brightness=float(np.mean(brightness_vals)) if brightness_vals else 0.0,
        lip_motion_std=float(np.std(open_ratios)) if len(open_ratios) > 2 else 0.0,
        dominant_failure_reason=dominant_failure,
    )


class WebcamLipRecorder:
    """Continuous background webcam monitor + on-demand hotkey recording."""

    def __init__(
        self,
        lip_guard: LipGuard,
        camera_index: int = 0,
        target_fps: int = 25,
        max_record_seconds: float = 20.0,
        preview: bool = False,
    ) -> None:
        self.lip_guard = lip_guard
        self.camera_index = camera_index
        self.target_fps = target_fps
        self.max_record_seconds = max_record_seconds
        self.preview = preview

        self._cap: Optional[cv2.VideoCapture] = None
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._lock = threading.Lock()

        self._latest_status = LipFrameStatus(face_detected=False, lips_visible=False, reason="no_face")
        self._recording = False
        self._rec_start_ts = 0.0
        self._dual_frames: List[np.ndarray] = []
        self._mouth_frames: List[np.ndarray] = []
        self._rec_statuses: List[LipFrameStatus] = []

    def start_camera(self) -> None:
        """Open the webcam and launch the background monitoring thread."""
        cap = cv2.VideoCapture(self.camera_index)
        if not cap.isOpened():
            raise RuntimeError(
                f"Unable to open webcam index {self.camera_index}. "
                "Check OS camera permissions or pass --camera <index>."
            )
        cap.set(cv2.CAP_PROP_FPS, self.target_fps)
        self._cap = cap
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._thread.start()

    def stop_camera(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        if self.preview:
            try:
                cv2.destroyAllWindows()
            except Exception:
                pass

    @property
    def latest_status(self) -> LipFrameStatus:
        with self._lock:
            return self._latest_status

    @property
    def is_recording(self) -> bool:
        with self._lock:
            return self._recording

    def start_recording(self) -> LipFrameStatus:
        """Begin buffering dual-view and mouth-crop frames."""
        with self._lock:
            self._dual_frames = []
            self._mouth_frames = []
            self._rec_statuses = []
            self._rec_start_ts = time.monotonic()
            self._recording = True
            return self._latest_status

    def stop_recording(self, out_dir: Optional[Path] = None) -> RecordingResult:
        """Stop recording and write out the dual-view and mouth-only MP4 files."""
        with self._lock:
            self._recording = False
            dual_frames = list(self._dual_frames)
            mouth_frames = list(self._mouth_frames)
            statuses = list(self._rec_statuses)
            elapsed = max(time.monotonic() - self._rec_start_ts, 0.1)

        actual_fps = len(statuses) / elapsed if statuses else float(self.target_fps)
        actual_fps = float(np.clip(actual_fps, 5.0, 60.0))
        return _finalize_recording(
            dual_frames=dual_frames,
            mouth_frames=mouth_frames,
            statuses=statuses,
            fps=actual_fps,
            out_dir=out_dir,
        )

    def _capture_loop(self) -> None:
        frame_interval = 1.0 / max(self.target_fps, 1)
        while not self._stop_event.is_set():
            t0 = time.monotonic()
            if self._cap is None:
                break
            ok, frame = self._cap.read()
            if not ok:
                time.sleep(0.02)
                continue

            status = self.lip_guard.analyze_frame(frame)
            with self._lock:
                self._latest_status = status
                if self._recording:
                    if (time.monotonic() - self._rec_start_ts) <= self.max_record_seconds:
                        self._dual_frames.append(self.lip_guard.extract_dual_view_frame(frame, status))
                        self._mouth_frames.append(self.lip_guard.extract_mouth_crop(frame, status, size=256))
                        self._rec_statuses.append(status)

                is_rec = self._recording
                rec_elapsed = time.monotonic() - self._rec_start_ts if is_rec else 0.0

            if self.preview:
                self._render_hud(frame, status, is_rec, rec_elapsed)

            sleep_s = frame_interval - (time.monotonic() - t0)
            if sleep_s > 0:
                time.sleep(sleep_s)

    @staticmethod
    def _render_hud(
        frame: np.ndarray,
        status: LipFrameStatus,
        is_recording: bool,
        rec_elapsed: float,
    ) -> None:
        hud = frame.copy()
        color = (0, 220, 0) if status.lips_visible else (0, 0, 255)
        if status.face_bbox is not None:
            x1, y1, x2, y2 = status.face_bbox
            cv2.rectangle(hud, (x1, y1), (x2, y2), (160, 160, 160), 1)
        if status.mouth_bbox is not None:
            mx1, my1, mx2, my2 = status.mouth_bbox
            cv2.rectangle(hud, (mx1, my1), (mx2, my2), color, 2)

        banner = f"REC {rec_elapsed:.1f}s | {status.human_message}" if is_recording else status.human_message
        cv2.rectangle(hud, (0, 0), (hud.shape[1], 36), (20, 20, 20), -1)
        cv2.putText(
            hud,
            banner,
            (10, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (0, 80, 255) if is_recording else color,
            2,
            cv2.LINE_AA,
        )
        cv2.imshow("Sub-vocalization Part 1 — Lip Reader HUD", hud)
        cv2.waitKey(1)
