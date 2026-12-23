#!/usr/bin/env python3
"""GitHub Actions Gmail Reporter for Quiet Voice (Sub-vocalization).

Matches the Chaverick/Select2Feedback pattern ($0/mo serverless reporting):
  - Fetches metrics & idle >= 30 min sessions from your Cloudflare Worker
  - Sends three types of calm, readable Gmail reports via SMTP (stdlib only):
      1. Session Usage Report (auto-fired every 15 min for sessions idle >= 30 min)
      2. Daily End-of-Day Summary (auto-fired each evening + manual button)
      3. Immediate Milestone Alert (90%, 95%, 98%, 99% via repository_dispatch)
"""

from __future__ import annotations

import html
import json
import os
import smtplib
import sys
import urllib.error
import urllib.request
from datetime import datetime, timezone
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from typing import Any, Callable, Dict, List, Optional, Tuple


def _fmt_pct(val: Optional[float]) -> str:
    return f"{val:.1f}%" if val is not None else "—"


def _esc(val: Any) -> str:
    return html.escape(str(val if val is not None else ""), quote=True)


def worker_request(
    worker_url: str,
    path: str,
    passcode: str = "",
    method: str = "GET",
    payload: Optional[Dict[str, Any]] = None,
    timeout: int = 20,
) -> Dict[str, Any]:
    base = worker_url.rstrip("/")
    url = f"{base}{path}"
    headers = {"Accept": "application/json", "User-Agent": "subvocalization-reporter/1.0"}
    if passcode:
        headers["X-App-Passcode"] = passcode
    data = None
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"

    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8")
        return json.loads(raw) if raw else {}


def format_session_email(
    session: Dict[str, Any],
    summary: Dict[str, Any],
    dashboard_url: str = "",
) -> Tuple[str, str, str]:
    """Build (subject, plain, html) for a 30-min idle Session Usage Report."""
    sid = session.get("session_id", "session")
    total_clips = int(session.get("total_utterances", 0))
    clean = session.get("clean_input_accuracy", {})
    deg = session.get("degraded_input_accuracy", {})
    ch = session.get("capture_health", {})
    v = summary.get("voiced_lip_only", {})
    s = summary.get("true_silent", {})

    subject = (
        f"[Quiet Voice Session] {total_clips} clips | "
        f"Clean Acc: {_fmt_pct(clean.get('word_accuracy_pct'))} | "
        f"Degraded: {_fmt_pct(deg.get('word_accuracy_pct'))}"
    )

    utt_lines: List[str] = []
    utt_rows_html: List[str] = []
    for u in session.get("utterances", [])[:25]:
        acc_val = u.get("lip_word_acc_personal")
        acc_str = _fmt_pct(acc_val * 100.0) if acc_val is not None else "—"
        edited_tag = " [STT edited]" if u.get("stt_was_edited") else ""
        truth = u.get("ground_truth_text", "")
        pred = u.get("lip_pred_personal") or "(pending / unreadable)"
        mode = u.get("mode", "")
        tier = u.get("capture_tier", "")
        utt_lines.append(
            f"  - [{mode} | {tier}] Acc={acc_str}{edited_tag}\n"
            f"      Truth : {truth}\n"
            f"      Lips  : {pred}"
        )
        utt_rows_html.append(
            "<tr>"
            f"<td style='padding:8px;border-bottom:1px solid #ece8df;'>{_esc(mode)} ({_esc(tier)})</td>"
            f"<td style='padding:8px;border-bottom:1px solid #ece8df;'>{_esc(truth)}{_esc(edited_tag)}</td>"
            f"<td style='padding:8px;border-bottom:1px solid #ece8df;'>{_esc(pred)}</td>"
            f"<td style='padding:8px;border-bottom:1px solid #ece8df;text-align:right;font-weight:600;'>{_esc(acc_str)}</td>"
            "</tr>"
        )

    plain = "\n".join(
        [
            f"Quiet Voice — Session Usage Report ({sid})",
            "=" * 56,
            f"Session Clips        : {total_clips} (Clean: {ch.get('clean_clips', 0)} | Degraded: {ch.get('degraded_clips', 0)})",
            "",
            "MODEL vs. INPUT ATTRIBUTION (This Session)",
            f"  Clean-Input Accuracy (Model Quality) : {_fmt_pct(clean.get('word_accuracy_pct'))} (n={clean.get('samples', 0)})",
            f"  Degraded-Input Accuracy (Dim/Partial): {_fmt_pct(deg.get('word_accuracy_pct'))} (n={deg.get('samples', 0)})",
            f"  Avg Lip Visibility / Brightness      : {_fmt_pct(ch.get('avg_lip_visibility_pct'))} / {ch.get('avg_mouth_brightness', 0):.1f}",
            f"  Voice STT Edit Rate                  : {_fmt_pct(ch.get('stt_edit_rate_pct'))}",
            "",
            "CUMULATIVE HELD-OUT ACCURACY (Unseen Clean Clips)",
            f"  Voiced Lip-Only Val  : {_fmt_pct(v.get('word_accuracy_pct'))} (n={v.get('val_samples', 0)})",
            f"  True-Silent Val      : {_fmt_pct(s.get('word_accuracy_pct'))} (n={s.get('val_samples', 0)})",
            "",
            "UTTERANCE LOG",
            *(utt_lines or ["  (no utterances)"]),
            *(["", f"Open Quiet Voice: {dashboard_url}"] if dashboard_url else []),
        ]
    )

    cta_html = (
        f"<p style='margin-top:20px;'><a href='{_esc(dashboard_url)}' "
        "style='color:#C96442;text-decoration:none;font-weight:600;'>Open Quiet Voice &rarr;</a></p>"
        if dashboard_url
        else ""
    )

    html_body = f"""
    <html><body style="font-family:-apple-system,BlinkMacSystemFont,'Inter',sans-serif;background:#FAF9F5;color:#1F1E1C;padding:24px;">
      <div style="max-width:660px;margin:0 auto;background:#FFFFFF;border:1px solid #e7e3da;border-radius:16px;padding:24px;">
        <div style="font-size:11px;text-transform:uppercase;letter-spacing:0.08em;color:#8A857C;">Session Usage Report · 30m Idle Trigger</div>
        <h2 style="font-family:Georgia,serif;font-weight:500;margin:6px 0 4px;">{total_clips} clips logged in session <code>{_esc(sid)}</code></h2>
        <p style="color:#5C5952;margin-top:0;font-size:14px;">
          Clean inputs: <b>{ch.get('clean_clips', 0)}</b> &bull; Degraded light/framing: <b>{ch.get('degraded_clips', 0)}</b>
        </p>
        <h3 style="font-size:14px;margin-top:20px;">Model vs. Input Attribution</h3>
        <ul style="line-height:1.65;font-size:14px;padding-left:18px;">
          <li><b>Clean-Input Accuracy (Pure Model):</b> {_fmt_pct(clean.get('word_accuracy_pct'))} (n={clean.get('samples', 0)})</li>
          <li><b>Degraded-Input Accuracy (Dim/Partial Lips):</b> {_fmt_pct(deg.get('word_accuracy_pct'))} (n={deg.get('samples', 0)})</li>
          <li><b>Capture Health:</b> {_fmt_pct(ch.get('avg_lip_visibility_pct'))} visibility · {ch.get('avg_mouth_brightness', 0):.1f}/255 mouth brightness</li>
          <li><b>Voice STT Edit Rate:</b> {_fmt_pct(ch.get('stt_edit_rate_pct'))}</li>
        </ul>
        <h3 style="font-size:14px;margin-top:20px;">Session Clips</h3>
        <table style="border-collapse:collapse;width:100%;font-size:13px;">
          <tr style="background:#F3F1EA;text-align:left;">
            <th style="padding:8px;">Mode / Tier</th>
            <th style="padding:8px;">Ground Truth</th>
            <th style="padding:8px;">Lip-Only Read</th>
            <th style="padding:8px;text-align:right;">Acc</th>
          </tr>
          {''.join(utt_rows_html)}
        </table>
        {cta_html}
      </div>
    </body></html>
    """.strip()
    return subject, plain, html_body


def format_daily_email(
    summary: Dict[str, Any],
    dashboard_url: str = "",
) -> Tuple[str, str, str]:
    """Build (subject, plain, html) for the Daily End-of-Day Report."""
    v = summary.get("voiced_lip_only", {})
    s = summary.get("true_silent", {})
    h = summary.get("capture_health_today", summary.get("capture_health", {}))
    mvi = summary.get("model_vs_input", {})
    clean_today = mvi.get("clean_input_today", {})
    deg_today = mvi.get("degraded_input_today", {})
    clean_7d = mvi.get("rolling_7d_clean", {})
    gap = summary.get("voiced_to_silent_gap_pct")
    date_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    subject = (
        f"[Quiet Voice Daily EOD] Clean Today: {_fmt_pct(clean_today.get('word_accuracy_pct'))} | "
        f"Silent Val: {_fmt_pct(s.get('word_accuracy_pct'))} (+{summary.get('utterances_last_24h', 0)} clips)"
    )

    conf_lines = [
        f"  - '{c['predicted_word']}' -> '{c['truth_word']}' ({c['count']}x)"
        for c in summary.get("top_confusions", [])[:8]
    ] or ["  (none recorded yet)"]

    plain = "\n".join(
        [
            f"Quiet Voice — Daily End-of-Day Report ({date_str})",
            "=" * 56,
            f"Today's Clips        : {summary.get('utterances_last_24h', 0)} (Total All-Time: {summary.get('total_utterances', 0)})",
            "",
            "MODEL vs. INPUT ATTRIBUTION (Today / Rolling 7-Day)",
            f"  Clean-Input Acc (Today)    : {_fmt_pct(clean_today.get('word_accuracy_pct'))} (n={clean_today.get('samples', 0)})",
            f"  Degraded-Input Acc (Today) : {_fmt_pct(deg_today.get('word_accuracy_pct'))} (n={deg_today.get('samples', 0)})",
            f"  Clean-Input Acc (7-Day)    : {_fmt_pct(clean_7d.get('word_accuracy_pct'))} (n={clean_7d.get('samples', 0)})",
            "",
            "NORTH-STAR HELD-OUT ACCURACY (Clean Unseen Validation Set)",
            f"  Voiced Lip-Only Word Acc   : {_fmt_pct(v.get('word_accuracy_pct'))} (n={v.get('val_samples', 0)})",
            f"  True-Silent Word Acc       : {_fmt_pct(s.get('word_accuracy_pct'))} (n={s.get('val_samples', 0)})",
            f"  Voiced -> Silent Gap       : {_fmt_pct(gap)}",
            "",
            "TODAY'S CAPTURE & FEEDBACK QUALITY",
            f"  Clean Capture Rate         : {_fmt_pct(h.get('clean_rate_pct'))} ({h.get('clean_clips', 0)} clean / {h.get('degraded_clips', 0)} degraded)",
            f"  Avg Lip Visibility         : {_fmt_pct(h.get('avg_lip_visibility_pct'))}",
            f"  Avg Mouth Brightness       : {h.get('avg_mouth_brightness', 0):.1f} / 255",
            f"  Voice STT Edit Rate        : {_fmt_pct(h.get('stt_edit_rate_pct'))}",
            f"  Avg Lip Decode Latency     : {h.get('avg_lip_latency_s', 0):.2f}s",
            "",
            "TOP PERSONAL HOMOPHENE CONFUSIONS",
            *conf_lines,
            *(["", f"Open Quiet Voice: {dashboard_url}"] if dashboard_url else []),
        ]
    )

    conf_html = "".join(
        f"<li><code>{_esc(c['predicted_word'])}</code> &rarr; <b>{_esc(c['truth_word'])}</b> ({c['count']}x)</li>"
        for c in summary.get("top_confusions", [])[:8]
    ) or "<li>No confusion pairs logged yet.</li>"

    cta_html = (
        f"<p style='margin-top:20px;'><a href='{_esc(dashboard_url)}' "
        "style='color:#C96442;text-decoration:none;font-weight:600;'>Open Quiet Voice &rarr;</a></p>"
        if dashboard_url
        else ""
    )

    html_body = f"""
    <html><body style="font-family:-apple-system,BlinkMacSystemFont,'Inter',sans-serif;background:#FAF9F5;color:#1F1E1C;padding:24px;">
      <div style="max-width:640px;margin:0 auto;background:#FFFFFF;border:1px solid #e7e3da;border-radius:16px;padding:24px;">
        <div style="font-size:11px;text-transform:uppercase;letter-spacing:0.08em;color:#8A857C;">Daily End-of-Day Summary · {date_str}</div>
        <h2 style="font-family:Georgia,serif;font-weight:500;margin:6px 0 4px;">Quiet Voice Daily Progress</h2>
        <p style="color:#5C5952;margin-top:0;font-size:14px;">
          Today: <b>+{summary.get('utterances_last_24h', 0)} clips</b> &bull; Total all-time: <b>{summary.get('total_utterances', 0)}</b>
        </p>
        <h3 style="font-size:14px;margin-top:18px;">Model vs. Input Attribution</h3>
        <table style="border-collapse:collapse;width:100%;font-size:13px;">
          <tr style="background:#F3F1EA;text-align:left;">
            <th style="padding:8px;">Metric</th>
            <th style="padding:8px;text-align:right;">Accuracy</th>
            <th style="padding:8px;text-align:right;">Samples</th>
          </tr>
          <tr>
            <td style="padding:8px;border-bottom:1px solid #ece8df;"><b>Clean-Input Accuracy (Today · Pure Model)</b></td>
            <td style="padding:8px;border-bottom:1px solid #ece8df;text-align:right;font-weight:600;color:#587B64;">{_fmt_pct(clean_today.get('word_accuracy_pct'))}</td>
            <td style="padding:8px;border-bottom:1px solid #ece8df;text-align:right;">{clean_today.get('samples', 0)}</td>
          </tr>
          <tr>
            <td style="padding:8px;border-bottom:1px solid #ece8df;">Degraded-Input Accuracy (Today · Dim/Partial)</td>
            <td style="padding:8px;border-bottom:1px solid #ece8df;text-align:right;">{_fmt_pct(deg_today.get('word_accuracy_pct'))}</td>
            <td style="padding:8px;border-bottom:1px solid #ece8df;text-align:right;">{deg_today.get('samples', 0)}</td>
          </tr>
          <tr>
            <td style="padding:8px;border-bottom:1px solid #ece8df;">Rolling 7-Day Clean Accuracy</td>
            <td style="padding:8px;border-bottom:1px solid #ece8df;text-align:right;">{_fmt_pct(clean_7d.get('word_accuracy_pct'))}</td>
            <td style="padding:8px;border-bottom:1px solid #ece8df;text-align:right;">{clean_7d.get('samples', 0)}</td>
          </tr>
          <tr>
            <td style="padding:8px;border-bottom:1px solid #ece8df;"><b>Voiced Lip-Only (Clean Unseen Val)</b></td>
            <td style="padding:8px;border-bottom:1px solid #ece8df;text-align:right;font-weight:600;">{_fmt_pct(v.get('word_accuracy_pct'))}</td>
            <td style="padding:8px;border-bottom:1px solid #ece8df;text-align:right;">{v.get('val_samples', 0)}</td>
          </tr>
          <tr>
            <td style="padding:8px;border-bottom:1px solid #ece8df;"><b>True-Silent (Clean Unseen Val)</b></td>
            <td style="padding:8px;border-bottom:1px solid #ece8df;text-align:right;font-weight:600;">{_fmt_pct(s.get('word_accuracy_pct'))}</td>
            <td style="padding:8px;border-bottom:1px solid #ece8df;text-align:right;">{s.get('val_samples', 0)}</td>
          </tr>
        </table>
        <h3 style="font-size:14px;margin-top:20px;">Today's Capture &amp; Feedback Quality</h3>
        <ul style="line-height:1.65;font-size:14px;padding-left:18px;">
          <li>Clean Capture Rate: <b>{_fmt_pct(h.get('clean_rate_pct'))}</b> ({h.get('clean_clips', 0)} clean / {h.get('degraded_clips', 0)} degraded)</li>
          <li>Avg Lip Visibility / Brightness: <b>{_fmt_pct(h.get('avg_lip_visibility_pct'))}</b> / <b>{h.get('avg_mouth_brightness', 0):.1f}</b></li>
          <li>Voice STT Edit Rate: <b>{_fmt_pct(h.get('stt_edit_rate_pct'))}</b></li>
          <li>Voiced &rarr; Silent Gap: <b>{_fmt_pct(gap)}</b></li>
        </ul>
        <h3 style="font-size:14px;margin-top:20px;">Words Learned From Your Edits</h3>
        <ul style="line-height:1.65;font-size:14px;padding-left:18px;">{conf_html}</ul>
        {cta_html}
      </div>
    </body></html>
    """.strip()
    return subject, plain, html_body


def format_milestone_alert_email(
    milestone: Dict[str, Any],
    summary: Dict[str, Any],
    dashboard_url: str = "",
) -> Tuple[str, str, str]:
    metric_name = milestone.get("metric_name", "voiced_lip_only")
    threshold = milestone.get("threshold_pct", 90)
    achieved = float(milestone.get("achieved_pct", 0.0))
    samples = int(milestone.get("sample_count", 0))
    label = "True-Silent Lip Reading" if metric_name == "true_silent" else "Voiced Lip-Only Reading"

    subject = f"MILESTONE REACHED: {label} crossed {threshold}% ({achieved:.1f}%)"
    plain = "\n".join(
        [
            f"CONGRATULATIONS! Quiet Voice just crossed {threshold}%!",
            "",
            f"Metric        : {label} (Clean-Input Held-Out Val)",
            f"Held-Out Score: {achieved:.1f}% (across {samples} unseen clips)",
            f"Total Dataset : {summary.get('total_utterances', 0)} clips logged",
            *(["", f"Open Quiet Voice: {dashboard_url}"] if dashboard_url else []),
        ]
    )
    cta_html = (
        f"<p style='margin-top:18px;'><a href='{_esc(dashboard_url)}' "
        "style='color:#C96442;text-decoration:none;font-weight:600;'>Open Quiet Voice &rarr;</a></p>"
        if dashboard_url
        else ""
    )
    html_body = f"""
    <html><body style="font-family:-apple-system,BlinkMacSystemFont,'Inter',sans-serif;background:#FAF9F5;color:#1F1E1C;padding:24px;">
      <div style="max-width:600px;margin:0 auto;background:#FFFFFF;border:1px solid #e7e3da;border-radius:16px;padding:24px;">
        <div style="font-size:11px;text-transform:uppercase;letter-spacing:0.08em;color:#587B64;font-weight:600;">Milestone Reached</div>
        <h2 style="font-family:Georgia,serif;font-weight:500;margin:6px 0 10px;">{threshold}% crossed on {_esc(label)}</h2>
        <p style="font-size:15px;line-height:1.6;">
          Your personal lip model just achieved <b>{achieved:.1f}% word accuracy</b> across
          <b>{samples} unseen clean validation clips</b> (total dataset: {summary.get('total_utterances', 0)} clips).
        </p>
        {cta_html}
      </div>
    </body></html>
    """.strip()
    return subject, plain, html_body


def send_gmail(
    gmail_address: str,
    gmail_app_password: str,
    to_email: str,
    subject: str,
    plain_body: str,
    html_body: str,
) -> None:
    msg = MIMEMultipart("alternative")
    msg["Subject"] = subject
    msg["From"] = gmail_address
    msg["To"] = to_email
    msg.attach(MIMEText(plain_body, "plain", "utf-8"))
    msg.attach(MIMEText(html_body, "html", "utf-8"))

    with smtplib.SMTP("smtp.gmail.com", 587, timeout=20) as server:
        server.starttls()
        server.login(gmail_address, gmail_app_password)
        server.sendmail(gmail_address, [to_email], msg.as_string())


def run_reporter(
    env: Dict[str, str],
    request_fn: Callable[..., Dict[str, Any]] = worker_request,
    mail_fn: Callable[[str, str, str, str, str, str], None] = send_gmail,
) -> Dict[str, Any]:
    worker_url = env.get("WORKER_URL", "").strip()
    passcode = env.get("APP_PASSCODE", "").strip()
    gmail_addr = env.get("GMAIL_ADDRESS", "").strip()
    gmail_pass = env.get("GMAIL_APP_PASSWORD", "").strip()
    to_email = env.get("REPORT_TO_EMAIL", "").strip() or gmail_addr
    dashboard_url = env.get("DASHBOARD_URL", "https://chaverick.github.io/Sub-vocalization/").strip()

    if not worker_url or not gmail_addr or not gmail_pass:
        return {
            "skipped": True,
            "reason": "Missing WORKER_URL, GMAIL_ADDRESS, or GMAIL_APP_PASSWORD secret.",
            "sent": [],
        }

    event_name = env.get("EVENT_NAME", "schedule").strip()
    event_action = env.get("EVENT_ACTION", "").strip()
    schedule_cron = env.get("SCHEDULE_CRON", "").strip()
    report_type = env.get("REPORT_TYPE", "auto").strip()
    force_send = env.get("FORCE_SEND", "false").strip().lower() in ("1", "true", "yes")
    raw_payload = env.get("EVENT_PAYLOAD", "").strip()
    event_payload = json.loads(raw_payload) if raw_payload else {}

    sent: List[str] = []

    # 1. Immediate Milestone Alert (repository_dispatch: milestone-hit)
    if event_name == "repository_dispatch" and event_action == "milestone-hit":
        summary = request_fn(worker_url, "/api/metrics", passcode)
        milestone = event_payload.get("milestone", {})
        subj, plain, html_body = format_milestone_alert_email(milestone, summary, dashboard_url)
        mail_fn(gmail_addr, gmail_pass, to_email, subj, plain, html_body)
        sent.append(f"milestone:{milestone.get('threshold_pct')}")
        return {"skipped": False, "sent": sent}

    # 2. Manual Daily Report (repository_dispatch: manual-daily-report or workflow_dispatch daily)
    if (event_name == "repository_dispatch" and event_action == "manual-daily-report") or (
        event_name == "workflow_dispatch" and report_type == "daily"
    ):
        summary = request_fn(worker_url, "/api/metrics", passcode)
        subj, plain, html_body = format_daily_email(summary, dashboard_url)
        mail_fn(gmail_addr, gmail_pass, to_email, subj, plain, html_body)
        sent.append("daily:manual")
        return {"skipped": False, "sent": sent}

    # 3. Scheduled (15-min idle session check OR evening Daily EOD) or workflow_dispatch auto/sessions
    pending = request_fn(worker_url, "/api/reports/pending", passcode)
    sessions = pending.get("pending_sessions", [])
    summary = pending.get("summary", {})
    sent_session_ids: List[str] = []

    for sess in sessions:
        subj, plain, html_body = format_session_email(sess, summary, dashboard_url)
        mail_fn(gmail_addr, gmail_pass, to_email, subj, plain, html_body)
        sid = sess.get("session_id")
        if sid:
            sent_session_ids.append(sid)
            sent.append(f"session:{sid}")

    is_daily_cron = event_name == "schedule" and schedule_cron == "0 4 * * *"
    should_send_daily = (is_daily_cron and (summary.get("utterances_last_24h", 0) > 0 or force_send)) or (
        event_name == "workflow_dispatch" and report_type == "auto" and force_send
    )

    daily_date: Optional[str] = None
    if should_send_daily:
        subj, plain, html_body = format_daily_email(summary, dashboard_url)
        mail_fn(gmail_addr, gmail_pass, to_email, subj, plain, html_body)
        daily_date = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        sent.append(f"daily:{daily_date}")

    if sent_session_ids or daily_date:
        mark_payload: Dict[str, Any] = {}
        if sent_session_ids:
            mark_payload["session_ids"] = sent_session_ids
        if daily_date:
            mark_payload["daily_date"] = daily_date
        request_fn(worker_url, "/api/reports/mark-sent", passcode, method="POST", payload=mark_payload)

    return {"skipped": False, "sent": sent}


def main() -> int:
    try:
        result = run_reporter(dict(os.environ))
        print(json.dumps(result, indent=2))
        return 0
    except urllib.error.HTTPError as err:
        print(f"Worker HTTP error {err.code}: {err.read().decode('utf-8', errors='replace')}", file=sys.stderr)
        return 1
    except Exception as err:
        print(f"Reporter failed: {err}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
