"""Tests for Part 1 hotkey cue -> lip guard -> transcribe -> clipboard -> re-paste workflow."""

from __future__ import annotations

import json
from pathlib import Path

from part1_lip_reader.app import LipReaderController
from part1_lip_reader.backends.mock_backend import MockLipReaderBackend
from part1_lip_reader.clipboard_paste import ClipboardPasteManager
from part1_lip_reader.config import AppConfig
from part1_lip_reader.dataset_logger import SessionDatasetLogger
from part1_lip_reader.lip_guard import LipFrameStatus
from part1_lip_reader.recorder import RecordingResult


class _FakeRecorder:
    def __init__(self, tmp_path: Path, lips_visible: bool = True, visible_frames: int = 20) -> None:
        self.tmp_path = tmp_path
        self.latest_status = LipFrameStatus(
            face_detected=lips_visible,
            lips_visible=lips_visible,
            reason="ok" if lips_visible else "no_face",
        )
        self.visible_frames = visible_frames
        self.is_recording = False

    def start_recording(self) -> LipFrameStatus:
        self.is_recording = True
        return self.latest_status

    def stop_recording(self) -> RecordingResult:
        self.is_recording = False
        dual = self.tmp_path / "dual_view.mp4"
        mouth = self.tmp_path / "mouth_only.mp4"
        dual.write_bytes(b"fake_mp4")
        mouth.write_bytes(b"fake_mp4")
        return RecordingResult(
            dual_view_video=dual,
            mouth_video=mouth,
            duration_s=1.0,
            fps=25.0,
            total_frames=25,
            visible_frames=self.visible_frames,
            avg_brightness=95.0,
            dominant_failure_reason="ok" if self.visible_frames >= 15 else "mouth_occluded",
        )


def test_blocks_recording_when_lips_not_visible(tmp_path: Path):
    logs: list[str] = []
    rec = _FakeRecorder(tmp_path, lips_visible=False)
    copied: list[str] = []
    clipboard = ClipboardPasteManager(copy_fn=copied.append, paste_fn=lambda: None)
    controller = LipReaderController(
        config=AppConfig(backend="mock"),
        recorder=rec,  # type: ignore[arg-type]
        backend=MockLipReaderBackend(),
        clipboard=clipboard,
        notify=logs.append,
    )

    state = controller.on_record_hotkey()
    assert state == "blocked:no_face"
    assert not rec.is_recording
    assert any("CAN'T READ" in line for line in logs)
    assert copied == []


def test_full_hotkey_record_transcribe_clipboard_and_repaste(tmp_path: Path):
    logs: list[str] = []
    copied: list[str] = []
    pastes: list[str] = []

    rec = _FakeRecorder(tmp_path, lips_visible=True, visible_frames=22)
    clipboard = ClipboardPasteManager(
        copy_fn=copied.append,
        paste_fn=lambda: pastes.append(copied[-1]),
    )
    cfg = AppConfig(backend="mock", auto_paste=False, save_dataset=True, dataset_dir=tmp_path / "ds")
    controller = LipReaderController(
        config=cfg,
        recorder=rec,  # type: ignore[arg-type]
        backend=MockLipReaderBackend("please run the unit tests"),
        clipboard=clipboard,
        dataset_logger=SessionDatasetLogger(cfg.dataset_dir),
        notify=logs.append,
    )

    # 1. Press record hotkey -> starts recording
    assert controller.on_record_hotkey() == "recording_started"
    assert rec.is_recording is True

    # 2. Press record hotkey again -> stops, transcribes, copies to clipboard
    assert controller.on_record_hotkey() == "transcribed"
    assert copied == ["please run the unit tests"]
    assert pastes == []  # auto_paste=False

    # 3. Press paste hotkey -> pastes into active chat box; press again -> re-pastes!
    assert controller.on_paste_hotkey() is True
    assert controller.on_paste_hotkey() is True
    assert pastes == ["please run the unit tests", "please run the unit tests"]

    # 4. Verify dataset session was logged cleanly
    meta_files = list(cfg.dataset_dir.glob("*/metadata.json"))
    assert len(meta_files) == 1
    meta = json.loads(meta_files[0].read_text())
    assert meta["text"] == "please run the unit tests"
    assert meta["visible_ratio"] == 0.88


def test_aborts_if_lips_disappear_mid_recording(tmp_path: Path):
    logs: list[str] = []
    copied: list[str] = []
    rec = _FakeRecorder(tmp_path, lips_visible=True, visible_frames=3)  # only 12% visible
    clipboard = ClipboardPasteManager(copy_fn=copied.append, paste_fn=lambda: None)
    controller = LipReaderController(
        config=AppConfig(backend="mock", min_visible_ratio=0.40),
        recorder=rec,  # type: ignore[arg-type]
        backend=MockLipReaderBackend("should not be returned"),
        clipboard=clipboard,
        notify=logs.append,
    )

    assert controller.on_record_hotkey() == "recording_started"
    result_state = controller.on_record_hotkey()
    assert result_state.startswith("unreadable:")
    assert copied == []
    assert any("Can't read your lips" in line for line in logs)
