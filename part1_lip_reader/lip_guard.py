"""Real-time face & lip visibility guard + dual-view (face + zoomed mouth) cropper.

Implements the explicit "when you can't see my lips, you can't read" check:
- Detects whether a face is present
- Verifies the mouth region is inside the frame, unoccluded, reasonably lit, and frontal
- Tracks mouth aperture so we know whether lips actually moved
- Produces side-by-side Dual-View frames (full face + 2x brightness-normalized mouth ROI)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np

BBox = Tuple[int, int, int, int]  # (x1, y1, x2, y2)

# Standard MediaPipe FaceMesh outer-lip landmark indices
_MP_LIP_INDICES = [
    61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291,
    308, 324, 318, 402, 317, 14, 87, 178, 88, 95,
    185, 40, 39, 37, 0, 267, 269, 270, 409,
]
_MP_UPPER_INNER_LIP = 13
_MP_LOWER_INNER_LIP = 14
_MP_LEFT_CORNER = 61
_MP_RIGHT_CORNER = 291
_MP_NOSE_TIP = 1
_MP_LEFT_CHEEK = 234
_MP_RIGHT_CHEEK = 454


@dataclass
class LipFrameStatus:
    """Per-frame visibility & tracking report."""

    face_detected: bool
    lips_visible: bool
    reason: str  # "ok", "no_face", "lips_out_of_frame", "head_turned", "low_light", "mouth_occluded"
    face_bbox: Optional[BBox] = None
    mouth_bbox: Optional[BBox] = None
    mouth_brightness: float = 0.0
    mouth_open_ratio: float = 0.0
    yaw_score: float = 0.0

    @property
    def human_message(self) -> str:
        messages = {
            "ok": "Lips visible — ready",
            "no_face": "Can't see your face or lips — step into camera view",
            "lips_out_of_frame": "Your lips are cut off at the edge of the frame",
            "head_turned": "Head turned too far sideways — face the camera",
            "low_light": "Too dark to read your lips — add desk lighting",
            "mouth_occluded": "Your mouth looks covered/occluded — uncover your lips",
        }
        return messages.get(self.reason, f"Lips not clearly visible ({self.reason})")


class LipGuard:
    """Tracks face/lip visibility using MediaPipe (preferred) or OpenCV Haar fallback."""

    def __init__(
        self,
        min_brightness: float = 28.0,
        max_yaw: float = 0.45,
        prefer_mediapipe: bool = True,
    ) -> None:
        self.min_brightness = min_brightness
        self.max_yaw = max_yaw
        self._mp_mesh = None
        self._face_cascade = None
        self.detector_name = "opencv_haar"

        if prefer_mediapipe:
            try:
                import mediapipe as mp  # type: ignore

                if hasattr(mp, "solutions") and hasattr(mp.solutions, "face_mesh"):
                    self._mp_mesh = mp.solutions.face_mesh.FaceMesh(
                        static_image_mode=False,
                        max_num_faces=1,
                        refine_landmarks=True,
                        min_detection_confidence=0.5,
                        min_tracking_confidence=0.5,
                    )
                    self.detector_name = "mediapipe_facemesh"
            except Exception:
                self._mp_mesh = None

        if self._mp_mesh is None:
            if hasattr(cv2, "CascadeClassifier") and hasattr(cv2, "data"):
                cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
                cascade = cv2.CascadeClassifier(cascade_path)
                if not cascade.empty():
                    self._face_cascade = cascade
            if self._face_cascade is None:
                self.detector_name = "fallback_heuristic"

        self._clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(4, 4))

    def close(self) -> None:
        if self._mp_mesh is not None:
            self._mp_mesh.close()
            self._mp_mesh = None

    def analyze_frame(self, frame_bgr: np.ndarray) -> LipFrameStatus:
        """Analyze a single BGR video frame and return lip visibility status."""
        if frame_bgr is None or frame_bgr.size == 0:
            return LipFrameStatus(face_detected=False, lips_visible=False, reason="no_face")

        if self._mp_mesh is not None:
            return self._analyze_mediapipe(frame_bgr)
        return self._analyze_opencv(frame_bgr)

    def _analyze_mediapipe(self, frame_bgr: np.ndarray) -> LipFrameStatus:
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        result = self._mp_mesh.process(rgb)  # type: ignore[union-attr]
        if not result.multi_face_landmarks:
            return LipFrameStatus(face_detected=False, lips_visible=False, reason="no_face")

        lm = result.multi_face_landmarks[0].landmark

        xs = [int(p.x * w) for p in lm]
        ys = [int(p.y * h) for p in lm]
        face_bbox = self._clamp_bbox((min(xs), min(ys), max(xs), max(ys)), w, h, pad_ratio=0.12)

        lip_xs = [lm[i].x * w for i in _MP_LIP_INDICES]
        lip_ys = [lm[i].y * h for i in _MP_LIP_INDICES]

        # Check if lip landmarks fall outside frame boundaries
        if min(lip_xs) < 2 or max(lip_xs) > w - 2 or min(lip_ys) < 2 or max(lip_ys) > h - 2:
            return LipFrameStatus(
                face_detected=True,
                lips_visible=False,
                reason="lips_out_of_frame",
                face_bbox=face_bbox,
            )

        raw_mouth = (int(min(lip_xs)), int(min(lip_ys)), int(max(lip_xs)), int(max(lip_ys)))
        mouth_bbox = self._clamp_bbox(raw_mouth, w, h, pad_ratio=0.45)

        # Estimate yaw from nose position relative to left/right cheeks
        nose_x = lm[_MP_NOSE_TIP].x
        left_x = lm[_MP_LEFT_CHEEK].x
        right_x = lm[_MP_RIGHT_CHEEK].x
        face_span = max(abs(right_x - left_x), 1e-5)
        yaw_score = abs(((nose_x - left_x) / face_span) - 0.5) * 2.0

        # Mouth aperture ratio (vertical opening / horizontal width)
        lip_w = max(abs(lm[_MP_RIGHT_CORNER].x - lm[_MP_LEFT_CORNER].x) * w, 1.0)
        lip_h = abs(lm[_MP_LOWER_INNER_LIP].y - lm[_MP_UPPER_INNER_LIP].y) * h
        open_ratio = float(lip_h / lip_w)

        return self._evaluate_mouth_quality(
            frame_bgr=frame_bgr,
            face_bbox=face_bbox,
            mouth_bbox=mouth_bbox,
            yaw_score=yaw_score,
            open_ratio=open_ratio,
        )

    def _analyze_opencv(self, frame_bgr: np.ndarray) -> LipFrameStatus:
        h, w = frame_bgr.shape[:2]
        if self._face_cascade is None:
            return LipFrameStatus(face_detected=False, lips_visible=False, reason="no_face")
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        faces = self._face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=4,
            minSize=(60, 60),
        )
        if len(faces) == 0:
            return LipFrameStatus(face_detected=False, lips_visible=False, reason="no_face")

        # Pick largest face
        fx, fy, fw, fh = max(faces, key=lambda r: r[2] * r[3])
        face_bbox = self._clamp_bbox((int(fx), int(fy), int(fx + fw), int(fy + fh)), w, h, pad_ratio=0.10)

        # Lower-middle 35% of frontal face corresponds reliably to the mouth region
        mx1 = int(fx + fw * 0.22)
        mx2 = int(fx + fw * 0.78)
        my1 = int(fy + fh * 0.62)
        my2 = int(fy + fh * 0.96)
        if my2 > h - 2 or my1 < 0 or mx1 < 0 or mx2 > w - 2:
            return LipFrameStatus(
                face_detected=True,
                lips_visible=False,
                reason="lips_out_of_frame",
                face_bbox=face_bbox,
            )

        mouth_bbox = (mx1, my1, mx2, my2)

        # Estimate mouth motion proxy via dark interior ratio in mouth ROI
        crop_gray = gray[my1:my2, mx1:mx2]
        open_ratio = float(np.std(crop_gray) / 255.0) if crop_gray.size else 0.0

        return self._evaluate_mouth_quality(
            frame_bgr=frame_bgr,
            face_bbox=face_bbox,
            mouth_bbox=mouth_bbox,
            yaw_score=0.0,
            open_ratio=open_ratio,
        )

    def _evaluate_mouth_quality(
        self,
        frame_bgr: np.ndarray,
        face_bbox: BBox,
        mouth_bbox: BBox,
        yaw_score: float,
        open_ratio: float,
    ) -> LipFrameStatus:
        x1, y1, x2, y2 = mouth_bbox
        crop = frame_bgr[y1:y2, x1:x2]
        if crop.size == 0 or (x2 - x1) < 12 or (y2 - y1) < 8:
            return LipFrameStatus(
                face_detected=True,
                lips_visible=False,
                reason="lips_out_of_frame",
                face_bbox=face_bbox,
                mouth_bbox=mouth_bbox,
                yaw_score=yaw_score,
            )

        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        brightness = float(np.mean(gray))
        contrast = float(np.std(gray))

        if yaw_score > self.max_yaw:
            return LipFrameStatus(
                face_detected=True,
                lips_visible=False,
                reason="head_turned",
                face_bbox=face_bbox,
                mouth_bbox=mouth_bbox,
                mouth_brightness=brightness,
                mouth_open_ratio=open_ratio,
                yaw_score=yaw_score,
            )

        if brightness < self.min_brightness:
            return LipFrameStatus(
                face_detected=True,
                lips_visible=False,
                reason="low_light",
                face_bbox=face_bbox,
                mouth_bbox=mouth_bbox,
                mouth_brightness=brightness,
                mouth_open_ratio=open_ratio,
                yaw_score=yaw_score,
            )

        # Very flat uniform patch over mouth (e.g., hand/sleeve covering lips) has near-zero texture
        if contrast < 6.0:
            return LipFrameStatus(
                face_detected=True,
                lips_visible=False,
                reason="mouth_occluded",
                face_bbox=face_bbox,
                mouth_bbox=mouth_bbox,
                mouth_brightness=brightness,
                mouth_open_ratio=open_ratio,
                yaw_score=yaw_score,
            )

        return LipFrameStatus(
            face_detected=True,
            lips_visible=True,
            reason="ok",
            face_bbox=face_bbox,
            mouth_bbox=mouth_bbox,
            mouth_brightness=brightness,
            mouth_open_ratio=open_ratio,
            yaw_score=yaw_score,
        )

    def extract_mouth_crop(
        self,
        frame_bgr: np.ndarray,
        status: LipFrameStatus,
        size: int = 256,
        enhance: bool = True,
    ) -> np.ndarray:
        """Return a square brightness-normalized crop focused on the mouth."""
        if status.mouth_bbox is not None:
            x1, y1, x2, y2 = status.mouth_bbox
            crop = frame_bgr[y1:y2, x1:x2]
        else:
            h, w = frame_bgr.shape[:2]
            crop = frame_bgr[int(h * 0.45):int(h * 0.9), int(w * 0.3):int(w * 0.7)]

        if crop.size == 0:
            crop = frame_bgr

        resized = cv2.resize(crop, (size, size), interpolation=cv2.INTER_CUBIC)
        if not enhance:
            return resized

        # CLAHE on L-channel normalizes dim desk webcams toward broadcast-like mouth contrast
        lab = cv2.cvtColor(resized, cv2.COLOR_BGR2LAB)
        l_chan, a_chan, b_chan = cv2.split(lab)
        l_eq = self._clahe.apply(l_chan)
        return cv2.cvtColor(cv2.merge((l_eq, a_chan, b_chan)), cv2.COLOR_LAB2BGR)

    def extract_dual_view_frame(
        self,
        frame_bgr: np.ndarray,
        status: LipFrameStatus,
        panel_size: int = 256,
    ) -> np.ndarray:
        """Build a FLARE-inspired side-by-side Dual-View frame: [Full Face | 2x Zoomed Mouth]."""
        if status.face_bbox is not None:
            fx1, fy1, fx2, fy2 = status.face_bbox
            face_crop = frame_bgr[fy1:fy2, fx1:fx2]
        else:
            face_crop = frame_bgr

        if face_crop.size == 0:
            face_crop = frame_bgr

        face_panel = cv2.resize(face_crop, (panel_size, panel_size), interpolation=cv2.INTER_AREA)
        mouth_panel = self.extract_mouth_crop(frame_bgr, status, size=panel_size, enhance=True)

        # Subtle label bar so VLMs immediately know right panel = zoomed lips
        cv2.putText(face_panel, "FACE", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 1, cv2.LINE_AA)
        cv2.putText(mouth_panel, "LIPS 2x", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1, cv2.LINE_AA)
        return np.hstack([face_panel, mouth_panel])

    @staticmethod
    def _clamp_bbox(bbox: BBox, width: int, height: int, pad_ratio: float = 0.0) -> BBox:
        x1, y1, x2, y2 = bbox
        bw = max(x2 - x1, 1)
        bh = max(y2 - y1, 1)
        px = int(bw * pad_ratio)
        py = int(bh * pad_ratio)
        return (
            max(0, x1 - px),
            max(0, y1 - py),
            min(width, x2 + px),
            min(height, y2 + py),
        )
