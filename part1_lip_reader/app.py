"""CLI & keyboard-hotkey state machine for Part 1: Silent Camera Lip Reader.

Workflow:
  1. Press record hotkey (default Ctrl+Shift+Space):
     - Checks LipGuard immediately. If your lips are not visible -> warns clearly
       ("Can't see your lips — adjust camera/lighting") instead of recording junk.
     - Otherwise starts capturing 25 FPS dual-view (full face + 2x mouth) video.
  2. Press record hotkey again:
     - Stops capture, verifies lip visibility across the clip.
     - Sends clip to Gemini / OpenAI / FLARE backend.
     - Copies clean transcript to clipboard (and auto-pastes if --auto-paste is set).
  3. Press paste hotkey (default Ctrl+Shift+V):
     - Pastes the latest transcript into whatever chat box has focus (can be pressed again
       anytime to re-paste).
"""

from __future__ import annotations

import argparse
import sys
import threading
import time
from pathlib import Path
from typing import Callable, Optional

from .backends import LipReadResult, LipReaderBackend, create_backend
from .clipboard_paste import ClipboardPasteManager
from .config import AppConfig
from .dataset_logger import SessionDatasetLogger
from .lip_guard import LipGuard
from .recorder import RecordingResult, WebcamLipRecorder, analyze_video_file


class LipReaderController:
    """Testable state machine orchestrating cue -> record -> guard -> transcribe -> paste."""

    def __init__(
        self,
        config: AppConfig,
        recorder: WebcamLipRecorder,
        backend: LipReaderBackend,
        clipboard: ClipboardPasteManager,
        dataset_logger: Optional[SessionDatasetLogger] = None,
        notify: Optional[Callable[[str], None]] = None,
    ) -> None:
        self.config = config
        self.recorder = recorder
        self.backend = backend
        self.clipboard = clipboard
        self.dataset_logger = dataset_logger
        self._notify = notify or print
        self._busy = False
        self._lock = threading.Lock()

    def on_record_hotkey(self) -> str:
        """Toggle recording on/off. Returns a concise status string."""
        with self._lock:
            if self._busy:
                msg = "[lipread] Still transcribing your previous clip — please wait."
                self._notify(msg)
                return "busy"

            if not self.recorder.is_recording:
                status = self.recorder.latest_status
                if not status.lips_visible and not self.config.allow_unseen_start:
                    msg = f"[lipread] CAN'T READ: {status.human_message}"
                    self._notify(msg)
                    return f"blocked:{status.reason}"

                self.recorder.start_recording()
                self._notify(
                    f"[lipread] RECORDING — mouth your message now. "
                    f"Press {self.config.record_hotkey} again to stop."
                )
                return "recording_started"

            # Stop recording & transcribe
            self._busy = True

        try:
            recording = self.recorder.stop_recording()
            return self._process_recording(recording)
        finally:
            with self._lock:
                self._busy = False

    def on_paste_hotkey(self) -> bool:
        """Paste (or re-paste) the latest transcript into the focused chat box."""
        ok = self.clipboard.paste_last()
        if ok:
            self._notify(f"[lipread] Pasted: {self.clipboard.last_text!r}")
        else:
            self._notify("[lipread] Nothing to paste yet — record a phrase first.")
        return ok

    def process_video_file(self, video_path: Path, lip_guard: LipGuard) -> LipReadResult:
        """Run LipGuard + backend transcription on a pre-recorded video file."""
        recording = analyze_video_file(video_path=video_path, lip_guard=lip_guard)
        return self._transcribe_and_dispatch(recording)

    def _process_recording(self, recording: RecordingResult) -> str:
        result = self._transcribe_and_dispatch(recording)
        return "transcribed" if result.readable else f"unreadable:{result.reason}"

    def _transcribe_and_dispatch(self, recording: RecordingResult) -> LipReadResult:
        readable_local, reason_local = recording.is_readable(
            min_visible_ratio=self.config.min_visible_ratio
        )
        if not readable_local:
            self._notify(f"[lipread] {reason_local}")
            return LipReadResult(
                readable=False,
                text="",
                backend=self.backend.name,
                reason=reason_local,
            )

        self._notify(
            f"[lipread] Captured {recording.duration_s:.1f}s "
            f"({int(recording.visible_ratio * 100)}% lips visible) — transcribing with {self.backend.name}..."
        )
        result = self.backend.transcribe(
            recording=recording,
            context_hint=self.config.context_hint,
        )

        if self.config.save_dataset and self.dataset_logger is not None:
            saved_path = self.dataset_logger.save(recording, result)
            self._notify(f"[lipread] Saved session to {saved_path}")

        if not result.readable or not result.text:
            self._notify(
                f"[lipread] Could not clearly read your lips ({result.reason}). "
                "Try brighter lighting or facing the camera directly."
            )
            return result

        self.clipboard.copy(result.text)
        self._notify(
            f"[lipread] COPIED ({result.latency_s:.1f}s, conf={result.confidence:.2f}):\n"
            f"  >> {result.text}"
        )
        if result.alternatives:
            self._notify(f"  (alternatives: {', '.join(result.alternatives[:3])})")

        if self.config.auto_paste:
            self.clipboard.paste_last()
            self._notify("[lipread] Auto-pasted into focused window.")
        else:
            self._notify(
                f"[lipread] Press Cmd/Ctrl+V or {self.config.paste_hotkey} to paste into chat."
            )
        return result


def _cmd_check_camera(config: AppConfig, seconds: float) -> int:
    guard = LipGuard(min_brightness=config.min_mouth_brightness, max_yaw=config.max_head_yaw)
    recorder = WebcamLipRecorder(
        lip_guard=guard,
        camera_index=config.camera_index,
        target_fps=config.capture_fps,
        preview=True,
    )
    print(f"[lipread] Detector: {guard.detector_name}. Checking camera for {seconds:.0f}s (Ctrl+C to stop)...")
    recorder.start_camera()
    try:
        end_ts = time.monotonic() + seconds
        while time.monotonic() < end_ts:
            st = recorder.latest_status
            print(
                f"\r  face={st.face_detected} lips_visible={st.lips_visible} "
                f"brightness={st.mouth_brightness:5.1f} yaw={st.yaw_score:.2f} | {st.human_message:<52}",
                end="",
                flush=True,
            )
            time.sleep(0.15)
        print()
    except KeyboardInterrupt:
        print()
    finally:
        recorder.stop_camera()
        guard.close()
    return 0


def _cmd_test_file(config: AppConfig, file_path: Path) -> int:
    guard = LipGuard(min_brightness=config.min_mouth_brightness, max_yaw=config.max_head_yaw)
    backend = create_backend(config)
    clipboard = ClipboardPasteManager()
    logger = SessionDatasetLogger(config.dataset_dir) if config.save_dataset else None
    dummy_recorder = WebcamLipRecorder(lip_guard=guard, camera_index=config.camera_index)
    controller = LipReaderController(
        config=config,
        recorder=dummy_recorder,
        backend=backend,
        clipboard=clipboard,
        dataset_logger=logger,
    )
    try:
        res = controller.process_video_file(file_path, lip_guard=guard)
        return 0 if res.readable else 2
    finally:
        guard.close()


def _cmd_run(config: AppConfig) -> int:
    from pynput import keyboard  # type: ignore

    guard = LipGuard(min_brightness=config.min_mouth_brightness, max_yaw=config.max_head_yaw)
    backend = create_backend(config)
    clipboard = ClipboardPasteManager()
    logger = SessionDatasetLogger(config.dataset_dir) if config.save_dataset else None
    recorder = WebcamLipRecorder(
        lip_guard=guard,
        camera_index=config.camera_index,
        target_fps=config.capture_fps,
        max_record_seconds=config.max_record_seconds,
        preview=config.preview,
    )
    controller = LipReaderController(
        config=config,
        recorder=recorder,
        backend=backend,
        clipboard=clipboard,
        dataset_logger=logger,
    )

    print("=" * 68)
    print("  Sub-vocalization — Part 1: Silent Camera Lip Reader (V1)")
    print("=" * 68)
    print(f"  Backend       : {backend.name}")
    print(f"  Lip Detector  : {guard.detector_name}")
    print(f"  Record Hotkey : {config.record_hotkey}  (press to start, press again to stop)")
    print(f"  Paste Hotkey  : {config.paste_hotkey}  (pastes/re-pastes into active chat box)")
    print(f"  Auto-Paste    : {config.auto_paste}")
    print(f"  Save Dataset  : {config.save_dataset} ({config.dataset_dir})")
    print("  Press Ctrl+C in this terminal to quit.")
    print("=" * 68)

    recorder.start_camera()

    def _trigger_record() -> None:
        threading.Thread(target=controller.on_record_hotkey, daemon=True).start()

    def _trigger_paste() -> None:
        threading.Thread(target=controller.on_paste_hotkey, daemon=True).start()

    hotkeys = keyboard.GlobalHotKeys(
        {
            config.record_hotkey: _trigger_record,
            config.paste_hotkey: _trigger_paste,
        }
    )
    hotkeys.start()

    try:
        while True:
            time.sleep(0.25)
    except KeyboardInterrupt:
        print("\n[lipread] Shutting down...")
    finally:
        hotkeys.stop()
        recorder.stop_camera()
        guard.close()
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="lipread",
        description="Part 1 Silent Camera Lip Reader with keyboard cues & clipboard/paste.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def _add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--backend", choices=["gemini", "openai", "flare", "mock"], help="Transcription backend")
        p.add_argument("--gemini-model", help="Gemini model ID (default: gemini-3-flash-preview)")
        p.add_argument("--openai-model", help="OpenAI model ID (default: gpt-6.3-astra)")
        p.add_argument("--flare-cmd", help="Shell command template for local FLARE/Auto-AVSR")
        p.add_argument("--rescorer", choices=["", "gemini", "openai"], help="Optional LLM rescorer for FLARE")
        p.add_argument("--fps", type=int, help="Target video sampling FPS sent to model (default: 15)")
        p.add_argument("--context", help="Optional mild domain context hint")
        p.add_argument("--save-dataset", action="store_true", help="Save clips + transcripts locally")

    run_p = sub.add_parser("run", help="Run the live global-hotkey lip reader daemon")
    _add_common(run_p)
    run_p.add_argument("--camera", type=int, help="Webcam index (default: 0)")
    run_p.add_argument("--record-hotkey", help="Global hotkey to start/stop recording")
    run_p.add_argument("--paste-hotkey", help="Global hotkey to paste/re-paste last transcript")
    run_p.add_argument("--auto-paste", action="store_true", help="Automatically paste right after transcribing")
    run_p.add_argument("--preview", action="store_true", help="Show live OpenCV HUD with lip visibility box")
    run_p.add_argument(
        "--allow-unseen-start",
        action="store_true",
        help="Allow starting recording even if lips are temporarily not detected at keypress",
    )

    test_p = sub.add_parser("test-file", help="Run LipGuard + transcription on a recorded MP4/MOV file")
    _add_common(test_p)
    test_p.add_argument("video", type=Path, help="Path to silent video clip")

    cam_p = sub.add_parser("check-camera", help="Check webcam framing, lip visibility, and lighting")
    cam_p.add_argument("--camera", type=int, help="Webcam index (default: 0)")
    cam_p.add_argument("--seconds", type=float, default=15.0, help="Duration to monitor (default: 15s)")

    serve_p = sub.add_parser("serve", help="Run the local Shadow-Mode FastAPI server for the Chrome Side Panel")
    _add_common(serve_p)
    serve_p.add_argument("--stt-backend", choices=["mlx", "gemini", "openai", "mock"], help="Voice STT backend")
    serve_p.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    serve_p.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765)")

    rep_p = sub.add_parser("report", help="Print or email the Daily Shadow-Mode Accuracy Report")
    rep_p.add_argument("--send", action="store_true", help="Send report via configured Gmail SMTP")
    rep_p.add_argument("--db", type=Path, default=Path("data/shadow.db"), help="Path to shadow SQLite DB")

    return parser


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    config = AppConfig.from_env()

    if getattr(args, "backend", None):
        config.backend = args.backend
    if getattr(args, "gemini_model", None):
        config.gemini_model = args.gemini_model
    if getattr(args, "openai_model", None):
        config.openai_model = args.openai_model
    if getattr(args, "flare_cmd", None):
        config.flare_cmd = args.flare_cmd
    if getattr(args, "rescorer", None) is not None:
        config.rescorer_backend = args.rescorer
    if getattr(args, "fps", None):
        config.api_fps = args.fps
    if getattr(args, "context", None):
        config.context_hint = args.context
    if getattr(args, "save_dataset", False):
        config.save_dataset = True
    if getattr(args, "camera", None) is not None:
        config.camera_index = args.camera
    if getattr(args, "record_hotkey", None):
        config.record_hotkey = args.record_hotkey
    if getattr(args, "paste_hotkey", None):
        config.paste_hotkey = args.paste_hotkey
    if getattr(args, "auto_paste", False):
        config.auto_paste = True
    if getattr(args, "preview", False):
        config.preview = True
    if getattr(args, "allow_unseen_start", False):
        config.allow_unseen_start = True

    if args.command == "check-camera":
        return _cmd_check_camera(config, seconds=args.seconds)
    if args.command == "test-file":
        return _cmd_test_file(config, file_path=args.video)
    if args.command == "run":
        return _cmd_run(config)
    if args.command == "serve":
        import uvicorn  # type: ignore

        from .server import create_app
        from .shadow.stt_backend import create_stt_backend

        stt = create_stt_backend(args.stt_backend) if args.stt_backend else None
        app = create_app(config=config, stt_backend=stt)
        print(f"[lipread] Shadow-Mode Server running at http://{args.host}:{args.port}")
        print("[lipread] Load chrome_extension/ in Chrome -> Extensions -> Load unpacked.")
        uvicorn.run(app, host=args.host, port=args.port)
        return 0
    if args.command == "report":
        from .shadow.reporter import EmailNotifier, format_daily_report
        from .shadow.store import ShadowStore

        store = ShadowStore(args.db)
        if args.send:
            notifier = EmailNotifier()
            res = notifier.send_daily_report(store)
            print(f"[lipread] Daily report result: {res}")
        else:
            subject, plain, _html = format_daily_report(store.get_metrics_summary())
            print(subject)
            print()
            print(plain)
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
