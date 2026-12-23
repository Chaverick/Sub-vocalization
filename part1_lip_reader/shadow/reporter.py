"""Session Usage (30-min idle), Daily End-of-Day, and Immediate Milestone Alert Emailer.

Sends three complementary reports:
  1. Session Usage Report: Fires automatically after 30 minutes of inactivity following any
     dictation session, breaking down THAT session's Model Accuracy (Clean Inputs) vs.
     Input Fragility (Degraded Inputs) + STT Edit Rate + per-utterance diff!
  2. Daily End-of-Day Report: Aggregates all voiced + silent sessions from today + 7-day trend.
  3. Immediate Milestone Alert: Fires once the moment Clean Held-Out Accuracy crosses
     90%, 95%, 98%, or 99% (with a minimum sample floor so luck doesn't false-trigger).
"""

from __future__ import annotations

import os
import smtplib
from datetime import datetime, timezone
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from .store import MilestoneHit, ShadowStore


def _fmt_pct(val: Optional[float]) -> str:
    return f"{val:.1f}%" if val is not None else "—"


def format_session_report(
    session_summary: Dict[str, Any],
    overall_summary: Dict[str, Any],
) -> tuple[str, str, str]:
    """Build (subject, plain, html) for the 30-min post-session usage report."""
    sid = session_summary["session_id"]
    clean = session_summary["clean_input_accuracy"]
    deg = session_summary["degraded_input_accuracy"]
    ch = session_summary["capture_health"]

    subject = (
        f"[Sub-vocalization Session] {session_summary['total_utterances']} clips | "
        f"Clean-Input Acc: {_fmt_pct(clean['word_accuracy_pct'])} | "
        f"Degraded Acc: {_fmt_pct(deg['word_accuracy_pct'])}"
    )

    utt_lines = []
    utt_rows_html = []
    for u in session_summary.get("utterances", [])[:20]:
        acc_str = _fmt_pct(u["lip_word_acc_personal"] * 100.0) if u["lip_word_acc_personal"] is not None else "—"
        edited_tag = " [STT edited]" if u["stt_was_edited"] else ""
        utt_lines.append(
            f"  - [{u['mode']} | {u['capture_tier']}] Acc={acc_str}{edited_tag}\n"
            f"      Truth : {u['ground_truth_text']}\n"
            f"      Lips  : {u['lip_pred_personal'] or '(pending/unreadable)'}"
        )
        utt_rows_html.append(
            f"<tr>"
            f"<td style='padding:6px;border:1px solid #ddd;'>{u['mode']} ({u['capture_tier']})</td>"
            f"<td style='padding:6px;border:1px solid #ddd;'>{u['ground_truth_text']}{edited_tag}</td>"
            f"<td style='padding:6px;border:1px solid #ddd;'>{u['lip_pred_personal'] or '—'}</td>"
            f"<td style='padding:6px;border:1px solid #ddd;text-align:right;'><b>{acc_str}</b></td>"
            f"</tr>"
        )

    plain = "\n".join(
        [
            f"Sub-vocalization Session Usage Report ({sid})",
            "=" * 58,
            f"Session Clips         : {session_summary['total_utterances']} (Clean: {ch['clean_clips']} | Degraded: {ch['degraded_clips']})",
            "",
            "MODEL vs. INPUT ATTRIBUTION (This Session)",
            f"  Clean-Input Accuracy (Model Quality) : {_fmt_pct(clean['word_accuracy_pct'])} (n={clean['samples']})",
            f"  Degraded-Input Accuracy (Bad Light/Angle): {_fmt_pct(deg['word_accuracy_pct'])} (n={deg['samples']})",
            f"  Avg Lip Visibility / Brightness      : {_fmt_pct(ch['avg_lip_visibility_pct'])} / {ch['avg_mouth_brightness']:.1f}",
            f"  Voice STT Edit Rate                  : {_fmt_pct(ch['stt_edit_rate_pct'])}",
            "",
            "CUMULATIVE HELD-OUT PROGRESS",
            f"  Voiced Lip-Only (Clean Val) : {_fmt_pct(overall_summary['voiced_lip_only']['word_accuracy_pct'])} (n={overall_summary['voiced_lip_only']['val_samples']})",
            f"  True-Silent (Clean Val)     : {_fmt_pct(overall_summary['true_silent']['word_accuracy_pct'])} (n={overall_summary['true_silent']['val_samples']})",
            "",
            "UTTERANCE LOG",
            *(utt_lines or ["  (no utterances)"]),
        ]
    )

    html = f"""
    <html><body style="font-family:-apple-system,BlinkMacSystemFont,sans-serif;color:#111;max-width:680px;">
      <h2>Session Usage Report (30-min Idle Trigger)</h2>
      <p style="color:#555;">Session <code>{sid}</code> &bull; <b>{session_summary['total_utterances']} clips</b>
         (Clean: <b>{ch['clean_clips']}</b> | Degraded light/framing: <b>{ch['degraded_clips']}</b>)</p>
      <h3>Model vs. Input Attribution</h3>
      <ul>
        <li><b>Clean-Input Accuracy (Pure Model):</b> {_fmt_pct(clean['word_accuracy_pct'])} (n={clean['samples']})</li>
        <li><b>Degraded-Input Accuracy (Dim/Partial Lips):</b> {_fmt_pct(deg['word_accuracy_pct'])} (n={deg['samples']})</li>
        <li><b>Capture Health:</b> {_fmt_pct(ch['avg_lip_visibility_pct'])} visibility, {ch['avg_mouth_brightness']:.1f}/255 mouth brightness</li>
        <li><b>Voice STT Edit Rate:</b> {_fmt_pct(ch['stt_edit_rate_pct'])}</li>
      </ul>
      <h3>Session Clips</h3>
      <table style="border-collapse:collapse;width:100%;font-size:13px;">
        <tr style="background:#f4f6f8;">
          <th style="text-align:left;padding:6px;border:1px solid #ddd;">Mode / Tier</th>
          <th style="text-align:left;padding:6px;border:1px solid #ddd;">Ground Truth</th>
          <th style="text-align:left;padding:6px;border:1px solid #ddd;">Lip-Only Prediction</th>
          <th style="text-align:right;padding:6px;border:1px solid #ddd;">Acc</th>
        </tr>
        {''.join(utt_rows_html)}
      </table>
    </body></html>
    """.strip()
    return subject, plain, html


def format_daily_report(summary: Dict[str, Any]) -> tuple[str, str, str]:
    """Return (subject, plain_text_body, html_body) for the Daily End-of-Day Digest."""
    v = summary["voiced_lip_only"]
    s = summary["true_silent"]
    h = summary["capture_health_today"]
    mvi = summary["model_vs_input"]
    gap = summary["voiced_to_silent_gap_pct"]
    date_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    subject = (
        f"[Sub-vocalization Daily EOD] Clean Today: {_fmt_pct(mvi['clean_input_today']['word_accuracy_pct'])} | "
        f"Silent Val: {_fmt_pct(s['word_accuracy_pct'])} (+{summary['utterances_last_24h']} clips)"
    )

    conf_lines = [
        f"  - '{c['predicted_word']}' -> '{c['truth_word']}' ({c['count']}x)"
        for c in summary.get("top_confusions", [])[:8]
    ] or ["  (none recorded yet)"]

    plain = "\n".join(
        [
            f"Sub-vocalization Daily End-of-Day Report ({date_str})",
            "=" * 58,
            f"Today's Clips         : {summary['utterances_last_24h']} (Total All-Time: {summary['total_utterances']})",
            "",
            "MODEL vs. INPUT ATTRIBUTION (Today / Rolling 7-Day)",
            f"  Clean-Input Acc (Today)    : {_fmt_pct(mvi['clean_input_today']['word_accuracy_pct'])} (n={mvi['clean_input_today']['samples']})",
            f"  Degraded-Input Acc (Today) : {_fmt_pct(mvi['degraded_input_today']['word_accuracy_pct'])} (n={mvi['degraded_input_today']['samples']})",
            f"  Clean-Input Acc (7-Day)    : {_fmt_pct(mvi['rolling_7d_clean']['word_accuracy_pct'])} (n={mvi['rolling_7d_clean']['samples']})",
            "",
            "NORTH-STAR HELD-OUT ACCURACY (Clean Unseen Validation Set)",
            f"  Voiced Lip-Only Word Acc : {_fmt_pct(v['word_accuracy_pct'])} (n={v['val_samples']})",
            f"  True-Silent Word Acc     : {_fmt_pct(s['word_accuracy_pct'])} (n={s['val_samples']} | Today: {_fmt_pct(s['today_word_accuracy_pct'])}, n={s['today_samples']})",
            f"  Personalization Lift     : {_fmt_pct(v['personalization_lift_pct'])} vs. stock baseline",
            f"  Voiced -> Silent Gap     : {_fmt_pct(gap)}",
            "",
            "TODAY'S CAPTURE & FEEDBACK QUALITY",
            f"  Clean Capture Rate       : {_fmt_pct(h['clean_rate_pct'])} ({h['clean_clips']} clean / {h['degraded_clips']} degraded)",
            f"  Avg Lip Visibility       : {_fmt_pct(h['avg_lip_visibility_pct'])}",
            f"  Avg Mouth Brightness     : {h['avg_mouth_brightness']:.1f} / 255",
            f"  Voice STT Edit Rate      : {_fmt_pct(h['stt_edit_rate_pct'])}",
            f"  Avg Lip Decode Latency   : {h['avg_lip_latency_s']:.2f}s",
            "",
            "TOP PERSONAL HOMOPHENE CONFUSIONS",
            *conf_lines,
        ]
    )

    conf_html = "".join(
        f"<li><code>{c['predicted_word']}</code> &rarr; <b>{c['truth_word']}</b> ({c['count']}x)</li>"
        for c in summary.get("top_confusions", [])[:8]
    ) or "<li>No confusion pairs logged yet.</li>"

    html = f"""
    <html><body style="font-family:-apple-system,BlinkMacSystemFont,sans-serif;color:#111;max-width:640px;">
      <h2 style="margin-bottom:4px;">Sub-vocalization Daily EOD Report ({date_str})</h2>
      <p style="color:#555;margin-top:0;">Today: <b>+{summary['utterances_last_24h']} clips</b> &bull; Total: <b>{summary['total_utterances']}</b></p>
      <h3>Model vs. Input Attribution</h3>
      <table style="border-collapse:collapse;width:100%;margin:8px 0;">
        <tr style="background:#f4f6f8;">
          <th style="text-align:left;padding:8px;border:1px solid #ddd;">Metric</th>
          <th style="text-align:right;padding:8px;border:1px solid #ddd;">Accuracy</th>
          <th style="text-align:right;padding:8px;border:1px solid #ddd;">Samples</th>
        </tr>
        <tr>
          <td style="padding:8px;border:1px solid #ddd;"><b>Clean-Input Accuracy (Today — Pure Model)</b></td>
          <td style="text-align:right;padding:8px;border:1px solid #ddd;"><b>{_fmt_pct(mvi['clean_input_today']['word_accuracy_pct'])}</b></td>
          <td style="text-align:right;padding:8px;border:1px solid #ddd;">{mvi['clean_input_today']['samples']}</td>
        </tr>
        <tr>
          <td style="padding:8px;border:1px solid #ddd;">Degraded-Input Accuracy (Today — Dim/Partial)</td>
          <td style="text-align:right;padding:8px;border:1px solid #ddd;">{_fmt_pct(mvi['degraded_input_today']['word_accuracy_pct'])}</td>
          <td style="text-align:right;padding:8px;border:1px solid #ddd;">{mvi['degraded_input_today']['samples']}</td>
        </tr>
        <tr>
          <td style="padding:8px;border:1px solid #ddd;"><b>Voiced Lip-Only (Clean Held-Out Val)</b></td>
          <td style="text-align:right;padding:8px;border:1px solid #ddd;"><b>{_fmt_pct(v['word_accuracy_pct'])}</b></td>
          <td style="text-align:right;padding:8px;border:1px solid #ddd;">{v['val_samples']}</td>
        </tr>
        <tr>
          <td style="padding:8px;border:1px solid #ddd;"><b>True-Silent (Clean Held-Out Val)</b></td>
          <td style="text-align:right;padding:8px;border:1px solid #ddd;"><b>{_fmt_pct(s['word_accuracy_pct'])}</b></td>
          <td style="text-align:right;padding:8px;border:1px solid #ddd;">{s['val_samples']}</td>
        </tr>
      </table>
      <h3>Today's Capture & Feedback Quality</h3>
      <ul>
        <li>Clean Capture Rate: <b>{_fmt_pct(h['clean_rate_pct'])}</b> ({h['clean_clips']} clean / {h['degraded_clips']} degraded)</li>
        <li>Avg Lip Visibility / Brightness: <b>{_fmt_pct(h['avg_lip_visibility_pct'])}</b> / <b>{h['avg_mouth_brightness']:.1f}</b></li>
        <li>Voice STT Edit Rate: <b>{_fmt_pct(h['stt_edit_rate_pct'])}</b></li>
        <li>Voiced &rarr; Silent Gap: <b>{_fmt_pct(gap)}</b></li>
      </ul>
      <h3>Top Personal Homophene Confusions</h3>
      <ul>{conf_html}</ul>
    </body></html>
    """.strip()
    return subject, plain, html


def format_milestone_email(hit: MilestoneHit, summary: Dict[str, Any]) -> tuple[str, str, str]:
    label = "True-Silent Lip Reading" if hit.metric_name == "true_silent" else "Voiced Lip-Only Reading"
    subject = f"MILESTONE REACHED: {label} crossed {hit.threshold_pct}% ({hit.achieved_pct:.1f}%)"
    plain = "\n".join(
        [
            f"CONGRATULATIONS! Your personal lip reader just crossed {hit.threshold_pct}%!",
            "",
            f"Metric        : {label} (Clean-Input Held-Out Val)",
            f"Held-Out Score: {hit.achieved_pct:.1f}% (across {hit.sample_count} unseen clips)",
            f"Total Dataset : {summary['total_utterances']} clips logged",
        ]
    )
    html = f"""
    <html><body style="font-family:-apple-system,BlinkMacSystemFont,sans-serif;color:#111;max-width:600px;">
      <h2>Milestone Reached: {hit.threshold_pct}% ({label})</h2>
      <p>Your personal lip reader just achieved <b>{hit.achieved_pct:.1f}% word accuracy</b>
         across <b>{hit.sample_count} unseen clean validation clips</b>
         (total dataset: {summary['total_utterances']} clips).</p>
    </body></html>
    """.strip()
    return subject, plain, html


class EmailNotifier:
    """Sends Session (30-min idle), Daily EOD, and Milestone emails via SMTP or local archive."""

    def __init__(
        self,
        smtp_host: Optional[str] = None,
        smtp_port: Optional[int] = None,
        smtp_user: Optional[str] = None,
        smtp_password: Optional[str] = None,
        to_email: Optional[str] = None,
        fallback_dir: Path = Path("data/reports"),
        transport_fn: Optional[Callable[[str, str, str], None]] = None,
    ) -> None:
        self.smtp_host = smtp_host or os.getenv("SMTP_HOST", "smtp.gmail.com")
        self.smtp_port = int(smtp_port or os.getenv("SMTP_PORT", "587"))
        self.smtp_user = smtp_user or os.getenv("SMTP_USER", "")
        self.smtp_password = smtp_password or os.getenv("SMTP_APP_PASSWORD", "")
        self.to_email = to_email or os.getenv("ALERT_TO_EMAIL", self.smtp_user)
        self.fallback_dir = Path(fallback_dir)
        self._transport_fn = transport_fn

    @property
    def is_smtp_configured(self) -> bool:
        return bool(self.smtp_user and self.smtp_password and self.to_email)

    def send(self, subject: str, plain_body: str, html_body: str) -> Dict[str, Any]:
        if self._transport_fn is not None:
            self._transport_fn(subject, plain_body, html_body)
            return {"delivered": True, "channel": "custom_transport", "subject": subject}

        if self.is_smtp_configured:
            msg = MIMEMultipart("alternative")
            msg["Subject"] = subject
            msg["From"] = self.smtp_user
            msg["To"] = self.to_email
            msg.attach(MIMEText(plain_body, "plain", "utf-8"))
            msg.attach(MIMEText(html_body, "html", "utf-8"))

            with smtplib.SMTP(self.smtp_host, self.smtp_port, timeout=15) as server:
                server.starttls()
                server.login(self.smtp_user, self.smtp_password)
                server.sendmail(self.smtp_user, [self.to_email], msg.as_string())
            return {"delivered": True, "channel": "smtp", "to": self.to_email, "subject": subject}

        self.fallback_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        out_path = self.fallback_dir / f"report_{stamp}.html"
        out_path.write_text(f"<!-- {subject} -->\n{html_body}", encoding="utf-8")
        return {
            "delivered": False,
            "channel": "local_archive",
            "path": str(out_path),
            "subject": subject,
        }

    def send_daily_report(self, store: ShadowStore) -> Dict[str, Any]:
        summary = store.get_metrics_summary()
        subject, plain, html = format_daily_report(summary)
        return self.send(subject, plain, html)

    def send_idle_session_reports(
        self,
        store: ShadowStore,
        idle_minutes: int = 30,
        now_dt: Optional[datetime] = None,
    ) -> List[Dict[str, Any]]:
        """Find any session idle >= `idle_minutes`, send its usage report, and mark it sent."""
        idle_ids = store.find_idle_unreported_sessions(idle_minutes=idle_minutes, now_dt=now_dt)
        if not idle_ids:
            return []
        overall = store.get_metrics_summary()
        sent: List[Dict[str, Any]] = []
        for sid in idle_ids:
            sess = store.get_session_summary(sid)
            if sess is None:
                continue
            subject, plain, html = format_session_report(sess, overall)
            res = self.send(subject, plain, html)
            res["session_id"] = sid
            store.mark_session_reported(sid, now_dt=now_dt)
            sent.append(res)
        return sent

    def check_and_alert_milestones(
        self,
        store: ShadowStore,
        min_val_samples: int = 15,
    ) -> List[Dict[str, Any]]:
        hits = store.check_new_milestones(min_val_samples=min_val_samples)
        if not hits:
            return []
        summary = store.get_metrics_summary()
        results: List[Dict[str, Any]] = []
        for hit in hits:
            subject, plain, html = format_milestone_email(hit, summary)
            res = self.send(subject, plain, html)
            res["milestone"] = {
                "metric_name": hit.metric_name,
                "threshold_pct": hit.threshold_pct,
                "achieved_pct": hit.achieved_pct,
            }
            results.append(res)
        return results
