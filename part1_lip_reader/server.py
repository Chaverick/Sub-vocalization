"""Lean FastAPI server bridging the Quiet Voice Web App / Chrome Side Panel & Cloud/M4 ML.

Handles:
  - Optional personal Passcode protection (`APP_PASSCODE` env var) for public cloud hosting
  - Fast Voice STT (Gemini / OpenAI / Apple M4 mlx-whisper) for Shadow Mode
  - Background Shadow Lip-Only evaluation (audio stripped) + Personal Confusion Memory
  - Inline typo corrections -> updates ground truth & confusion table
  - Clean-vs-Degraded Model-vs-Input Attribution metrics + 12-sentence silent drills
  - Automatic 30-min Idle Session Emailer + Daily EOD Emailer + 90/95/98/99% Milestone Alerts
  - Single persistent `DATA_DIR` volume mount (e.g. `/app/data` on Railway / Render)
"""

from __future__ import annotations

import asyncio
import hmac
import os
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import BackgroundTasks, Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .backends import LipReaderBackend, create_backend
from .config import AppConfig
from .recorder import RecordingResult
from .shadow.reporter import EmailNotifier
from .shadow.store import CALIBRATION_DRILLS, ShadowStore
from .shadow.stt_backend import VoiceSTTBackend, create_stt_backend


class CorrectionPayload(BaseModel):
    corrected_text: str


class ShadowService:
    """Coordinates STT, background Lip-Only shadow eval, SQLite metrics, and email alerts."""

    def __init__(
        self,
        config: AppConfig,
        store: ShadowStore,
        lip_backend: LipReaderBackend,
        stt_backend: VoiceSTTBackend,
        notifier: EmailNotifier,
        media_dir: Path = Path("data/shadow_media"),
        min_val_samples: int = 15,
    ) -> None:
        self.config = config
        self.store = store
        self.lip_backend = lip_backend
        self.stt_backend = stt_backend
        self.notifier = notifier
        self.media_dir = Path(media_dir)
        self.media_dir.mkdir(parents=True, exist_ok=True)
        self.min_val_samples = min_val_samples

    def _build_recording_stub(
        self,
        video_path: Path,
        visible_ratio: float,
        avg_brightness: float,
        duration_s: float,
    ) -> RecordingResult:
        fps = float(self.config.capture_fps)
        total_frames = max(10, int(round(max(duration_s, 0.5) * fps)))
        visible_frames = int(round(total_frames * max(0.0, min(1.0, visible_ratio))))
        return RecordingResult(
            dual_view_video=video_path,
            mouth_video=video_path,
            duration_s=max(duration_s, 0.5),
            fps=fps,
            total_frames=total_frames,
            visible_frames=visible_frames,
            avg_brightness=avg_brightness,
            dominant_failure_reason="ok" if visible_ratio >= self.config.min_visible_ratio else "no_face",
        )

    def run_shadow_lip_eval(
        self,
        utterance_id: str,
        video_path: Path,
        visible_ratio: float,
        avg_brightness: float,
        duration_s: float,
    ) -> Dict[str, Any]:
        """Run independent Lip-Only inference (audio stripped) & check 90/95/98/99% milestones."""
        rec = self._build_recording_stub(video_path, visible_ratio, avg_brightness, duration_s)
        readable, reason = rec.is_readable(min_visible_ratio=self.config.min_visible_ratio)
        if not readable:
            return {"utterance_id": utterance_id, "readable": False, "reason": reason}

        personal_hint = " ".join(
            p for p in [self.config.context_hint, self.store.build_personal_confusion_hint()] if p
        )
        t0 = time.monotonic()
        res = self.lip_backend.transcribe(rec, context_hint=personal_hint)
        elapsed = time.monotonic() - t0

        eval_info = self.store.record_lip_evaluation(
            utterance_id=utterance_id,
            lip_pred_personal=res.text if res.readable else "",
            latency_s=elapsed,
        )
        alerts = self.notifier.check_and_alert_milestones(
            self.store,
            min_val_samples=self.min_val_samples,
        )
        return {
            "utterance_id": utterance_id,
            "readable": res.readable,
            "lip_text": res.text,
            "confidence": res.confidence,
            "reason": res.reason,
            "eval": eval_info,
            "milestone_alerts": alerts,
        }


def create_app(
    config: Optional[AppConfig] = None,
    store: Optional[ShadowStore] = None,
    lip_backend: Optional[LipReaderBackend] = None,
    stt_backend: Optional[VoiceSTTBackend] = None,
    notifier: Optional[EmailNotifier] = None,
    media_dir: Optional[Path] = None,
    min_val_samples: int = 15,
    app_passcode: Optional[str] = None,
) -> FastAPI:
    """Build the FastAPI app serving the Shadow-Mode API and Quiet Voice Web App."""
    cfg = config or AppConfig.from_env()
    data_root = Path(os.getenv("DATA_DIR", "data"))
    resolved_passcode = (
        app_passcode if app_passcode is not None else os.getenv("APP_PASSCODE", "")
    ).strip()

    svc = ShadowService(
        config=cfg,
        store=store or ShadowStore(Path(os.getenv("LIPREAD_DB_PATH", str(data_root / "shadow.db")))),
        lip_backend=lip_backend or create_backend(cfg),
        stt_backend=stt_backend or create_stt_backend(),
        notifier=notifier or EmailNotifier(fallback_dir=data_root / "reports"),
        media_dir=media_dir or (data_root / "shadow_media"),
        min_val_samples=min_val_samples,
    )

    idle_minutes = int(os.getenv("SESSION_IDLE_MINUTES", "30"))
    eod_utc_hour = int(os.getenv("DAILY_EOD_UTC_HOUR", "4"))

    async def _report_scheduler() -> None:
        while True:
            try:
                svc.notifier.send_idle_session_reports(svc.store, idle_minutes=idle_minutes)
                now = datetime.now(timezone.utc)
                today_key = now.strftime("%Y-%m-%d")
                if now.hour >= eod_utc_hour and not svc.store.has_daily_report_been_sent(today_key):
                    if svc.store.get_metrics_summary()["utterances_last_24h"] > 0:
                        svc.notifier.send_daily_report(svc.store)
                        svc.store.mark_daily_report_sent(today_key)
            except Exception:
                pass
            await asyncio.sleep(60)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        task = asyncio.create_task(_report_scheduler())
        try:
            yield
        finally:
            task.cancel()

    app = FastAPI(title="Quiet Voice (Sub-vocalization) Server", version="0.3.0", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.state.service = svc

    def require_passcode(x_app_passcode: Optional[str] = Header(default=None)) -> None:
        if not resolved_passcode:
            return
        provided = (x_app_passcode or "").strip()
        if not hmac.compare_digest(provided, resolved_passcode):
            raise HTTPException(status_code=401, detail="Invalid or missing passcode.")

    @app.get("/api/health")
    def health() -> Dict[str, Any]:
        return {
            "status": "ok",
            "auth_required": bool(resolved_passcode),
            "lip_backend": svc.lip_backend.name,
            "stt_backend": svc.stt_backend.name,
            "smtp_configured": svc.notifier.is_smtp_configured,
            "confusions_learned": len(svc.store.get_top_confusions(limit=50)),
        }

    @app.get("/api/auth/check", dependencies=[Depends(require_passcode)])
    def auth_check() -> Dict[str, bool]:
        return {"ok": True}

    @app.get("/api/drills", dependencies=[Depends(require_passcode)])
    def drills() -> Dict[str, Any]:
        return {"drills": CALIBRATION_DRILLS}

    @app.get("/api/metrics", dependencies=[Depends(require_passcode)])
    def metrics() -> Dict[str, Any]:
        return svc.store.get_metrics_summary()

    @app.post("/api/utterance", dependencies=[Depends(require_passcode)])
    async def submit_utterance(
        background_tasks: BackgroundTasks,
        mode: str = Form("voiced_shadow"),
        visible_ratio: float = Form(1.0),
        avg_brightness: float = Form(90.0),
        duration_s: float = Form(2.0),
        expected_prompt: str = Form(""),
        language: str = Form("en"),
        video: UploadFile = File(...),
        audio: Optional[UploadFile] = File(None),
    ) -> Dict[str, Any]:
        utterance_id = uuid.uuid4().hex[:12]
        clip_dir = svc.media_dir / utterance_id
        clip_dir.mkdir(parents=True, exist_ok=True)

        video_ext = Path(video.filename or "clip.webm").suffix or ".webm"
        video_path = clip_dir / f"dual_view{video_ext}"
        video_path.write_bytes(await video.read())

        audio_path_str = ""
        stt_text = ""
        if audio is not None:
            audio_ext = Path(audio.filename or "voice.webm").suffix or ".webm"
            audio_path = clip_dir / f"voice{audio_ext}"
            audio_path.write_bytes(await audio.read())
            audio_path_str = str(audio_path)
            if mode == "voiced_shadow":
                stt_text = svc.stt_backend.transcribe_audio(audio_path, language=language)

        if mode == "voiced_shadow":
            split = svc.store.create_utterance(
                utterance_id=utterance_id,
                mode=mode,
                stt_text=stt_text,
                ground_truth_text=expected_prompt or stt_text,
                visible_ratio=visible_ratio,
                avg_brightness=avg_brightness,
                duration_s=duration_s,
                video_path=str(video_path),
                audio_path=audio_path_str,
            )
            background_tasks.add_task(
                svc.run_shadow_lip_eval,
                utterance_id,
                video_path,
                visible_ratio,
                avg_brightness,
                duration_s,
            )
            return {
                "utterance_id": utterance_id,
                "mode": mode,
                "split": split,
                "text": stt_text,
                "readable": bool(stt_text),
                "shadow_eval": "queued",
            }

        split = svc.store.create_utterance(
            utterance_id=utterance_id,
            mode=mode,
            stt_text="",
            ground_truth_text=expected_prompt,
            visible_ratio=visible_ratio,
            avg_brightness=avg_brightness,
            duration_s=duration_s,
            video_path=str(video_path),
        )
        eval_res = svc.run_shadow_lip_eval(
            utterance_id=utterance_id,
            video_path=video_path,
            visible_ratio=visible_ratio,
            avg_brightness=avg_brightness,
            duration_s=duration_s,
        )
        return {
            "utterance_id": utterance_id,
            "mode": mode,
            "split": split,
            "text": eval_res.get("lip_text", ""),
            "readable": bool(eval_res.get("readable", False)),
            "reason": eval_res.get("reason", "ok"),
            "eval": eval_res.get("eval"),
            "milestone_alerts": eval_res.get("milestone_alerts", []),
        }

    @app.post("/api/utterance/{utterance_id}/correct", dependencies=[Depends(require_passcode)])
    def correct_utterance(utterance_id: str, payload: CorrectionPayload) -> Dict[str, Any]:
        updated = svc.store.apply_user_correction(utterance_id, payload.corrected_text)
        if updated is None:
            raise HTTPException(status_code=404, detail="Utterance not found or empty correction.")
        alerts = svc.notifier.check_and_alert_milestones(
            svc.store,
            min_val_samples=svc.min_val_samples,
        )
        updated["milestone_alerts"] = alerts
        return updated

    @app.post("/api/report/send", dependencies=[Depends(require_passcode)])
    def send_daily_report() -> Dict[str, Any]:
        return svc.notifier.send_daily_report(svc.store)

    ext_dir = Path(__file__).resolve().parent.parent / "chrome_extension"
    if ext_dir.exists():
        @app.get("/")
        def root_ui() -> FileResponse:
            return FileResponse(ext_dir / "sidepanel.html")

        @app.get("/sidepanel.css")
        def root_css() -> FileResponse:
            return FileResponse(ext_dir / "sidepanel.css")

        @app.get("/sidepanel.js")
        def root_js() -> FileResponse:
            return FileResponse(ext_dir / "sidepanel.js")

        app.mount("/ui", StaticFiles(directory=str(ext_dir)), name="ui")

    return app
