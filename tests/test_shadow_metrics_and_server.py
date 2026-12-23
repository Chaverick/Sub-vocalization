"""Tests for Shadow-Mode metrics, Clean-vs-Degraded tiers, 30-min idle sessions, milestones & FastAPI."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

from fastapi.testclient import TestClient

from part1_lip_reader.backends.mock_backend import MockLipReaderBackend
from part1_lip_reader.config import AppConfig
from part1_lip_reader.server import create_app
from part1_lip_reader.shadow.metrics import compute_alignment_metrics
from part1_lip_reader.shadow.reporter import EmailNotifier, format_daily_report
from part1_lip_reader.shadow.store import ShadowStore
from part1_lip_reader.shadow.stt_backend import MockVoiceSTTBackend


def test_wer_cer_and_homophene_confusion_extraction():
    m = compute_alignment_metrics(
        reference="I dropped my keys under the seat.",
        hypothesis="I dropped my knees under the seat",
    )
    assert m.ref_words == 7
    assert m.substitutions == 1
    assert m.deletions == 0
    assert m.insertions == 0
    assert abs(m.wer - (1 / 7)) < 1e-3
    assert m.word_accuracy > 0.85
    assert m.char_accuracy > 0.92
    assert m.confusion_pairs == [("knees", "keys")]


def test_clean_vs_degraded_stratification_and_milestone_deduplication(tmp_path: Path):
    store = ShadowStore(tmp_path / "shadow.db")
    sent_emails: list[tuple[str, str, str]] = []
    notifier = EmailNotifier(transport_fn=lambda s, p, h: sent_emails.append((s, p, h)))

    # 1. Clean train-split error IS learned into Personal Confusion Memory
    store.create_utterance(
        "tr_clean",
        mode="voiced_shadow",
        stt_text="check the git diff",
        visible_ratio=0.95,
        avg_brightness=95.0,
        forced_split="train",
    )
    store.record_lip_evaluation("tr_clean", lip_pred_personal="check the get diff")
    confs = store.get_top_confusions()
    assert len(confs) == 1
    assert confs[0]["predicted_word"] == "get"
    assert confs[0]["truth_word"] == "git"

    # 2. Degraded (dim lighting) train-split error must NOT pollute Confusion Memory
    store.create_utterance(
        "tr_dark",
        mode="voiced_shadow",
        stt_text="open the terminal",
        visible_ratio=0.50,
        avg_brightness=22.0,
        forced_split="train",
    )
    store.record_lip_evaluation("tr_dark", lip_pred_personal="close the apple")
    assert all(c["predicted_word"] != "apple" for c in store.get_top_confusions())

    # 3. Clean vs Degraded metrics separate Model Quality from Input Fragility
    summary = store.get_metrics_summary()
    assert summary["model_vs_input"]["clean_input_today"]["samples"] == 1
    assert summary["model_vs_input"]["degraded_input_today"]["samples"] == 1
    assert summary["model_vs_input"]["clean_input_today"]["word_accuracy_pct"] > 70.0
    assert summary["model_vs_input"]["degraded_input_today"]["word_accuracy_pct"] < 40.0

    # 4. Silent Check-In milestones: below min_val_samples=3 should NOT fire
    for i in range(2):
        uid = f"sil_{i}"
        store.create_utterance(
            uid,
            mode="silent_checkin",
            ground_truth_text="open a new tab",
            visible_ratio=0.96,
            avg_brightness=85.0,
            forced_split="val",
        )
        store.record_lip_evaluation(uid, lip_pred_personal="open a new tab")
    assert notifier.check_and_alert_milestones(store, min_val_samples=3) == []

    # 5. 3rd clean silent validation clip crosses 90/95/98/99% -> fires ONCE per threshold
    store.create_utterance(
        "sil_2",
        mode="silent_checkin",
        ground_truth_text="open a new tab",
        visible_ratio=0.96,
        avg_brightness=85.0,
        forced_split="val",
    )
    store.record_lip_evaluation("sil_2", lip_pred_personal="open a new tab")
    alerts = notifier.check_and_alert_milestones(store, min_val_samples=3)
    assert [a["milestone"]["threshold_pct"] for a in alerts] == [90, 95, 98, 99]
    assert len(sent_emails) == 4
    assert notifier.check_and_alert_milestones(store, min_val_samples=3) == []

    subject, plain, html = format_daily_report(store.get_metrics_summary())
    assert "Daily EOD" in subject
    assert "MODEL vs. INPUT ATTRIBUTION" in plain
    assert "Clean-Input Accuracy" in html


def test_30_minute_idle_session_report_trigger(tmp_path: Path):
    store = ShadowStore(tmp_path / "sess.db")
    sent_subjects: list[str] = []
    notifier = EmailNotifier(transport_fn=lambda s, p, h: sent_subjects.append(s))

    t0 = datetime(2026, 12, 23, 18, 0, tzinfo=timezone.utc)
    store.create_utterance(
        "u1",
        mode="voiced_shadow",
        stt_text="run pytest now",
        visible_ratio=0.94,
        avg_brightness=90.0,
        now_dt=t0,
    )
    store.record_lip_evaluation("u1", lip_pred_personal="run pytest now")

    # 10 minutes later: same session, not idle yet -> should NOT send
    store.create_utterance(
        "u2",
        mode="voiced_shadow",
        stt_text="push the branch",
        visible_ratio=0.55,
        avg_brightness=30.0,
        now_dt=t0 + timedelta(minutes=10),
    )
    store.record_lip_evaluation("u2", lip_pred_personal="bush the bench")
    assert notifier.send_idle_session_reports(store, idle_minutes=30, now_dt=t0 + timedelta(minutes=25)) == []

    # 31 minutes after last utterance (t0 + 41m) -> fires Session Report ONCE!
    sent = notifier.send_idle_session_reports(store, idle_minutes=30, now_dt=t0 + timedelta(minutes=41))
    assert len(sent) == 1
    assert "Session" in sent_subjects[0]
    assert "Clean-Input Acc: 100.0%" in sent_subjects[0]

    # Calling again must NOT double-send
    assert notifier.send_idle_session_reports(store, idle_minutes=30, now_dt=t0 + timedelta(minutes=50)) == []


def test_fastapi_shadow_mode_and_hosted_web_ui(tmp_path: Path):
    sent_emails: list[str] = []
    app = create_app(
        config=AppConfig(backend="mock"),
        store=ShadowStore(tmp_path / "api.db"),
        lip_backend=MockLipReaderBackend("check the get diff and run unit tests"),
        stt_backend=MockVoiceSTTBackend("check the git diff and run unit tests"),
        notifier=EmailNotifier(transport_fn=lambda s, p, h: sent_emails.append(s)),
        media_dir=tmp_path / "media",
        min_val_samples=5,
    )
    client = TestClient(app)

    assert client.get("/").status_code == 200
    assert client.get("/sidepanel.js").status_code == 200
    assert client.get("/api/health").status_code == 200
    assert len(client.get("/api/drills").json()["drills"]) == 12

    resp = client.post(
        "/api/utterance",
        data={"mode": "voiced_shadow", "visible_ratio": "0.95", "avg_brightness": "102", "duration_s": "2.4"},
        files={
            "video": ("dual_view.webm", b"fake_video_bytes", "video/webm"),
            "audio": ("voice.webm", b"fake_audio_bytes", "audio/webm"),
        },
    )
    assert resp.status_code == 200
    uid = resp.json()["utterance_id"]

    corr = client.post(
        f"/api/utterance/{uid}/correct",
        json={"corrected_text": "check the git diff and run pytest"},
    )
    assert corr.status_code == 200
    assert corr.json()["stt_was_edited"] is True

    sil = client.post(
        "/api/utterance",
        data={
            "mode": "silent_checkin",
            "visible_ratio": "0.92",
            "avg_brightness": "95",
            "duration_s": "2.0",
            "expected_prompt": "check the get diff and run unit tests",
        },
        files={"video": ("dual_view.webm", b"fake_video_bytes", "video/webm")},
    )
    assert sil.status_code == 200
    assert sil.json()["eval"]["word_accuracy"] == 1.0

    metrics = client.get("/api/metrics").json()
    assert metrics["total_utterances"] == 2
    assert metrics["true_silent"]["val_samples"] == 1
    assert metrics["true_silent"]["today_word_accuracy_pct"] == 100.0

    rep = client.post("/api/report/send").json()
    assert rep["delivered"] is True
    assert len(sent_emails) == 1


def test_passcode_auth_protects_hosted_endpoints(tmp_path: Path):
    app = create_app(
        config=AppConfig(backend="mock"),
        store=ShadowStore(tmp_path / "auth.db"),
        lip_backend=MockLipReaderBackend("hello"),
        stt_backend=MockVoiceSTTBackend("hello"),
        notifier=EmailNotifier(transport_fn=lambda s, p, h: None),
        media_dir=tmp_path / "media",
        app_passcode="secret-pin-123",
    )
    client = TestClient(app)

    # Public health & UI stay accessible; API endpoints require passcode
    health = client.get("/api/health").json()
    assert health["auth_required"] is True
    assert client.get("/").status_code == 200
    assert client.get("/api/metrics").status_code == 401
    assert client.get("/api/metrics", headers={"X-App-Passcode": "wrong"}).status_code == 401

    # Valid passcode unlocks all endpoints
    ok_headers = {"X-App-Passcode": "secret-pin-123"}
    assert client.get("/api/auth/check", headers=ok_headers).status_code == 200
    assert client.get("/api/metrics", headers=ok_headers).status_code == 200
