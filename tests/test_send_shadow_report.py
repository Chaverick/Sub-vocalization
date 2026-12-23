"""Unit tests for scripts/send_shadow_report.py (GitHub Actions Gmail reporter)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import send_shadow_report as reporter  # noqa: E402


SAMPLE_SUMMARY = {
    "total_utterances": 42,
    "utterances_last_24h": 12,
    "voiced_lip_only": {"val_samples": 16, "word_accuracy_pct": 91.2},
    "true_silent": {"val_samples": 8, "word_accuracy_pct": 84.5},
    "voiced_to_silent_gap_pct": 6.7,
    "model_vs_input": {
        "clean_input_today": {"samples": 10, "word_accuracy_pct": 92.0},
        "degraded_input_today": {"samples": 2, "word_accuracy_pct": 55.0},
        "rolling_7d_clean": {"samples": 35, "word_accuracy_pct": 89.4},
    },
    "capture_health_today": {
        "clean_clips": 10,
        "degraded_clips": 2,
        "clean_rate_pct": 83.3,
        "avg_lip_visibility_pct": 94.2,
        "avg_mouth_brightness": 112.4,
        "stt_edit_rate_pct": 8.3,
        "avg_lip_latency_s": 1.45,
    },
    "top_confusions": [{"predicted_word": "knees", "truth_word": "keys", "count": 3}],
}

SAMPLE_SESSION = {
    "session_id": "sess_abc123",
    "total_utterances": 3,
    "clean_input_accuracy": {"samples": 2, "word_accuracy_pct": 90.0},
    "degraded_input_accuracy": {"samples": 1, "word_accuracy_pct": 50.0},
    "capture_health": {
        "clean_clips": 2,
        "degraded_clips": 1,
        "clean_rate_pct": 66.7,
        "avg_lip_visibility_pct": 91.0,
        "avg_mouth_brightness": 102.5,
        "stt_edit_rate_pct": 0.0,
        "avg_lip_latency_s": 1.3,
    },
    "utterances": [
        {
            "mode": "voiced_shadow",
            "capture_tier": "clean",
            "ground_truth_text": "check the deployment pipeline",
            "lip_pred_personal": "check the deployment pipeline",
            "lip_word_acc_personal": 1.0,
            "stt_was_edited": 0,
        }
    ],
}


def test_skips_gracefully_when_secrets_missing():
    res = reporter.run_reporter({"EVENT_NAME": "schedule"})
    assert res["skipped"] is True
    assert res["sent"] == []


def test_idle_session_cron_emails_and_marks_sent():
    calls = []
    emails = []

    def fake_req(worker_url, path, passcode="", method="GET", payload=None):
        calls.append((method, path, payload))
        if path == "/api/reports/pending":
            return {"pending_sessions": [SAMPLE_SESSION], "summary": SAMPLE_SUMMARY}
        return {"ok": True}

    def fake_mail(sender, pw, to, subject, plain, html_body):
        emails.append((to, subject, plain, html_body))

    res = reporter.run_reporter(
        {
            "WORKER_URL": "https://example.workers.dev",
            "APP_PASSCODE": "secret",
            "GMAIL_ADDRESS": "me@gmail.com",
            "GMAIL_APP_PASSWORD": "app-password",
            "EVENT_NAME": "schedule",
            "SCHEDULE_CRON": "*/15 * * * *",
        },
        request_fn=fake_req,
        mail_fn=fake_mail,
    )

    assert res["skipped"] is False
    assert res["sent"] == ["session:sess_abc123"]
    assert len(emails) == 1
    assert "Clean Acc: 90.0%" in emails[0][1]
    assert calls[-1] == ("POST", "/api/reports/mark-sent", {"session_ids": ["sess_abc123"]})


def test_milestone_dispatch_sends_immediate_alert():
    emails = []

    def fake_req(worker_url, path, passcode="", method="GET", payload=None):
        assert path == "/api/metrics"
        return SAMPLE_SUMMARY

    def fake_mail(sender, pw, to, subject, plain, html_body):
        emails.append((to, subject, plain, html_body))

    payload = json.dumps(
        {
            "milestone": {
                "metric_name": "voiced_lip_only",
                "threshold_pct": 90,
                "achieved_pct": 91.2,
                "sample_count": 16,
            }
        }
    )
    res = reporter.run_reporter(
        {
            "WORKER_URL": "https://example.workers.dev",
            "GMAIL_ADDRESS": "me@gmail.com",
            "GMAIL_APP_PASSWORD": "app-password",
            "EVENT_NAME": "repository_dispatch",
            "EVENT_ACTION": "milestone-hit",
            "EVENT_PAYLOAD": payload,
        },
        request_fn=fake_req,
        mail_fn=fake_mail,
    )

    assert res["sent"] == ["milestone:90"]
    assert len(emails) == 1
    assert "MILESTONE REACHED" in emails[0][1]
    assert "91.2%" in emails[0][2]


def test_daily_cron_sends_eod_and_marks_date():
    calls = []
    emails = []

    def fake_req(worker_url, path, passcode="", method="GET", payload=None):
        calls.append((method, path, payload))
        if path == "/api/reports/pending":
            return {"pending_sessions": [], "summary": SAMPLE_SUMMARY}
        return {"ok": True}

    def fake_mail(sender, pw, to, subject, plain, html_body):
        emails.append((to, subject, plain, html_body))

    res = reporter.run_reporter(
        {
            "WORKER_URL": "https://example.workers.dev",
            "GMAIL_ADDRESS": "me@gmail.com",
            "GMAIL_APP_PASSWORD": "app-password",
            "EVENT_NAME": "schedule",
            "SCHEDULE_CRON": "0 4 * * *",
        },
        request_fn=fake_req,
        mail_fn=fake_mail,
    )

    assert len(emails) == 1
    assert "Daily EOD" in emails[0][1]
    assert "Clean Today: 92.0%" in emails[0][1]
    assert calls[-1][1] == "/api/reports/mark-sent"
    assert "daily_date" in calls[-1][2]
    assert res["sent"][0].startswith("daily:")
