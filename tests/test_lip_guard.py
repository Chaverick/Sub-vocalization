"""Tests for Part 1 LipGuard visibility gating, dual-view crops, contact sheets & JSON parsing."""

from __future__ import annotations

import numpy as np

from part1_lip_reader.backends.base import build_lip_reading_prompt, parse_json_lip_result
from part1_lip_reader.backends.openai_backend import build_contact_sheets
from part1_lip_reader.lip_guard import LipFrameStatus, LipGuard


def test_blank_frame_reports_no_face():
    guard = LipGuard(prefer_mediapipe=False)
    black = np.zeros((480, 640, 3), dtype=np.uint8)
    status = guard.analyze_frame(black)
    assert status.face_detected is False
    assert status.lips_visible is False
    assert status.reason == "no_face"
    assert "Can't see" in status.human_message


def test_mouth_quality_rejects_dark_and_occluded_and_turned():
    guard = LipGuard(min_brightness=30.0, max_yaw=0.45, prefer_mediapipe=False)

    # Too dark mouth region
    dark_frame = np.full((200, 200, 3), 10, dtype=np.uint8)
    st_dark = guard._evaluate_mouth_quality(dark_frame, (10, 10, 190, 190), (60, 120, 140, 170), 0.1, 0.1)
    assert not st_dark.lips_visible
    assert st_dark.reason == "low_light"

    # Bright but totally uniform (e.g., flat sleeve/hand occluding mouth)
    flat_frame = np.full((200, 200, 3), 140, dtype=np.uint8)
    st_occ = guard._evaluate_mouth_quality(flat_frame, (10, 10, 190, 190), (60, 120, 140, 170), 0.1, 0.1)
    assert not st_occ.lips_visible
    assert st_occ.reason == "mouth_occluded"

    # High-contrast well-lit mouth but head turned too far
    rng = np.random.default_rng(0)
    textured = rng.integers(60, 210, size=(200, 200, 3), dtype=np.uint8)
    st_yaw = guard._evaluate_mouth_quality(textured, (10, 10, 190, 190), (60, 120, 140, 170), 0.65, 0.1)
    assert not st_yaw.lips_visible
    assert st_yaw.reason == "head_turned"

    # Frontal, well-lit, textured mouth -> passes!
    st_ok = guard._evaluate_mouth_quality(textured, (10, 10, 190, 190), (60, 120, 140, 170), 0.1, 0.15)
    assert st_ok.lips_visible is True
    assert st_ok.reason == "ok"


def test_dual_view_and_contact_sheets():
    guard = LipGuard(prefer_mediapipe=False)
    frame = np.full((480, 640, 3), 120, dtype=np.uint8)
    status = LipFrameStatus(
        face_detected=True,
        lips_visible=True,
        reason="ok",
        face_bbox=(180, 80, 460, 400),
        mouth_bbox=(260, 270, 380, 360),
    )
    dual = guard.extract_dual_view_frame(frame, status, panel_size=256)
    assert dual.shape == (256, 512, 3)

    mouth_frames = [guard.extract_mouth_crop(frame, status, size=192) for _ in range(30)]
    sheets = build_contact_sheets(mouth_frames, source_fps=25.0, target_fps=12)
    assert len(sheets) >= 1
    assert sheets[0].startswith(b"\xff\xd8")  # valid JPEG header


def test_json_lip_result_parsing_and_prompt():
    prompt = build_lip_reading_prompt(context_hint="coding", vsr_candidates=["open terminal"])
    assert "NEVER invent or hallucinate" in prompt
    assert "open terminal" in prompt

    raw = '```json\n{"readable": true, "text": "check git status", "confidence": 0.88, "alternatives": ["check it status"], "reason": "ok"}\n```'
    parsed = parse_json_lip_result(raw, backend_name="gemini:test", latency_s=1.2)
    assert parsed.readable is True
    assert parsed.text == "check git status"
    assert parsed.confidence == 0.88
    assert parsed.alternatives == ["check it status"]

    unreadable = parse_json_lip_result(
        '{"readable": false, "text": "", "confidence": 0.0, "reason": "hand covering mouth"}',
        backend_name="gemini:test",
        latency_s=0.8,
    )
    assert unreadable.readable is False
    assert unreadable.text == ""
    assert "hand" in unreadable.reason
