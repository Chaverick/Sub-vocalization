"""SQLite store for Shadow-Mode captures, stratified Model-vs-Input metrics, sessions & milestones."""

from __future__ import annotations

import hashlib
import sqlite3
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .metrics import compute_alignment_metrics

# Phonetically balanced English viseme & Indian-English/desk-friendly silent check-in drills
CALIBRATION_DRILLS: List[Dict[str, str]] = [
    {"id": "v01", "category": "visemes", "text": "Please pack my box with five dozen liquor jugs."},
    {"id": "v02", "category": "visemes", "text": "She sells seashells smoothly by the seashore."},
    {"id": "v03", "category": "visemes", "text": "Think through both paths before pushing the fix."},
    {"id": "v04", "category": "coding", "text": "Check the git diff and run the unit tests now."},
    {"id": "v05", "category": "desk", "text": "Open a new tab and summarize this document."},
    {"id": "v06", "category": "visemes", "text": "Move the blue button above the search bar."},
    {"id": "v07", "category": "coding", "text": "Wait five minutes while I review the pull request."},
    {"id": "v08", "category": "velars", "text": "Can you explain why this function throws an error?"},
    {"id": "v09", "category": "desk", "text": "Let's schedule a quick follow-up for Thursday afternoon."},
    {"id": "v10", "category": "digits", "text": "Zero, one, two, three, four, five, six, seven, eight, nine."},
    {"id": "v11", "category": "commands", "text": "Yes, no, stop, undo, paste, send, cancel, retry."},
    {"id": "v12", "category": "desk", "text": "Write a concise reply saying I will take a look today."},
]

MILESTONE_THRESHOLDS_PCT: Tuple[int, ...] = (90, 95, 98, 99)

# Capture Health gate separating "Model Accuracy" (clean inputs) from "Input Fragility" (degraded)
CLEAN_MIN_VISIBILITY = 0.85
CLEAN_MIN_BRIGHTNESS = 55.0


@dataclass
class MilestoneHit:
    metric_name: str  # "voiced_lip_only" or "true_silent"
    threshold_pct: int
    achieved_pct: float
    sample_count: int


def classify_capture_tier(visible_ratio: float, avg_brightness: float) -> str:
    """Tag clip as 'clean' (good framing + lighting) or 'degraded' (dim / partial lips)."""
    if visible_ratio >= CLEAN_MIN_VISIBILITY and avg_brightness >= CLEAN_MIN_BRIGHTNESS:
        return "clean"
    return "degraded"


def assign_split(utterance_id: str, val_ratio: float = 0.20) -> str:
    """Deterministic 80/20 train/val assignment so held-out evaluation is strictly leak-free."""
    digest = hashlib.sha256(utterance_id.encode("utf-8")).digest()
    bucket = int.from_bytes(digest[:4], "big") / float(2**32)
    return "val" if bucket < val_ratio else "train"


class ShadowStore:
    """Persistent SQLite tracker for utterances, sessions, confusion memory & milestones."""

    def __init__(self, db_path: Path = Path("data/shadow.db")) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    started_at TEXT NOT NULL,
                    last_activity_at TEXT NOT NULL,
                    report_sent_at TEXT
                );

                CREATE TABLE IF NOT EXISTS utterances (
                    id TEXT PRIMARY KEY,
                    session_id TEXT DEFAULT '',
                    created_at TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    split TEXT NOT NULL,
                    capture_tier TEXT NOT NULL DEFAULT 'clean',
                    stt_text TEXT DEFAULT '',
                    ground_truth_text TEXT DEFAULT '',
                    stt_was_edited INTEGER DEFAULT 0,
                    lip_pred_stock TEXT DEFAULT '',
                    lip_pred_personal TEXT DEFAULT '',
                    lip_word_acc_stock REAL,
                    lip_word_acc_personal REAL,
                    lip_cer_personal REAL,
                    visible_ratio REAL DEFAULT 0.0,
                    avg_brightness REAL DEFAULT 0.0,
                    duration_s REAL DEFAULT 0.0,
                    latency_s REAL DEFAULT 0.0,
                    video_path TEXT DEFAULT '',
                    audio_path TEXT DEFAULT ''
                );

                CREATE TABLE IF NOT EXISTS confusions (
                    predicted_word TEXT NOT NULL,
                    truth_word TEXT NOT NULL,
                    count INTEGER NOT NULL DEFAULT 1,
                    last_seen TEXT NOT NULL,
                    PRIMARY KEY (predicted_word, truth_word)
                );

                CREATE TABLE IF NOT EXISTS milestones_sent (
                    metric_name TEXT NOT NULL,
                    threshold_pct INTEGER NOT NULL,
                    achieved_pct REAL NOT NULL,
                    sample_count INTEGER NOT NULL,
                    sent_at TEXT NOT NULL,
                    PRIMARY KEY (metric_name, threshold_pct)
                );

                CREATE TABLE IF NOT EXISTS daily_reports_sent (
                    report_date TEXT PRIMARY KEY,
                    sent_at TEXT NOT NULL
                );
                """
            )

    def _get_or_create_active_session(
        self,
        conn: sqlite3.Connection,
        now_dt: datetime,
        idle_minutes: int = 30,
    ) -> str:
        """Attach to an unclosed session active within `idle_minutes`, else start a new one."""
        cutoff = (now_dt - timedelta(minutes=idle_minutes)).isoformat()
        row = conn.execute(
            """
            SELECT session_id FROM sessions
            WHERE report_sent_at IS NULL AND last_activity_at >= ?
            ORDER BY last_activity_at DESC
            LIMIT 1
            """,
            (cutoff,),
        ).fetchone()
        now_iso = now_dt.isoformat()
        if row is not None:
            sid = row["session_id"]
            conn.execute(
                "UPDATE sessions SET last_activity_at = ? WHERE session_id = ?",
                (now_iso, sid),
            )
            return sid

        sid = f"sess_{uuid.uuid4().hex[:10]}"
        conn.execute(
            "INSERT INTO sessions (session_id, started_at, last_activity_at) VALUES (?, ?, ?)",
            (sid, now_iso, now_iso),
        )
        return sid

    def create_utterance(
        self,
        utterance_id: str,
        mode: str,
        stt_text: str = "",
        ground_truth_text: str = "",
        visible_ratio: float = 0.0,
        avg_brightness: float = 0.0,
        duration_s: float = 0.0,
        video_path: str = "",
        audio_path: str = "",
        forced_split: Optional[str] = None,
        now_dt: Optional[datetime] = None,
        idle_minutes: int = 30,
    ) -> str:
        """Insert a new shadow/silent capture, attach to active session, and return split."""
        ts_dt = now_dt or datetime.now(timezone.utc)
        now_iso = ts_dt.isoformat()
        if forced_split is not None:
            split = forced_split
        elif mode == "silent_checkin":
            split = "val"
        else:
            split = assign_split(utterance_id)

        tier = classify_capture_tier(visible_ratio, avg_brightness)
        truth = ground_truth_text.strip() or stt_text.strip()

        with self._connect() as conn:
            session_id = self._get_or_create_active_session(conn, ts_dt, idle_minutes=idle_minutes)
            conn.execute(
                """
                INSERT INTO utterances (
                    id, session_id, created_at, mode, split, capture_tier,
                    stt_text, ground_truth_text, visible_ratio, avg_brightness,
                    duration_s, video_path, audio_path
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    utterance_id,
                    session_id,
                    now_iso,
                    mode,
                    split,
                    tier,
                    stt_text.strip(),
                    truth,
                    float(visible_ratio),
                    float(avg_brightness),
                    float(duration_s),
                    video_path,
                    audio_path,
                ),
            )
        return split

    def record_lip_evaluation(
        self,
        utterance_id: str,
        lip_pred_personal: str,
        lip_pred_stock: Optional[str] = None,
        latency_s: float = 0.0,
    ) -> Optional[Dict[str, Any]]:
        """Score lip-only predictions against stored ground truth and update confusion memory."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT ground_truth_text, split, capture_tier FROM utterances WHERE id = ?",
                (utterance_id,),
            ).fetchone()
            if row is None:
                return None

            truth = row["ground_truth_text"] or ""
            split = row["split"]
            personal_m = compute_alignment_metrics(truth, lip_pred_personal) if truth else None
            stock_m = (
                compute_alignment_metrics(truth, lip_pred_stock)
                if (truth and lip_pred_stock is not None)
                else None
            )

            conn.execute(
                """
                UPDATE utterances
                SET lip_pred_personal = ?,
                    lip_pred_stock = COALESCE(?, lip_pred_stock),
                    lip_word_acc_personal = ?,
                    lip_word_acc_stock = COALESCE(?, lip_word_acc_stock),
                    lip_cer_personal = ?,
                    latency_s = ?
                WHERE id = ?
                """,
                (
                    lip_pred_personal.strip(),
                    lip_pred_stock.strip() if lip_pred_stock is not None else None,
                    personal_m.word_accuracy if personal_m else None,
                    stock_m.word_accuracy if stock_m else None,
                    personal_m.cer if personal_m else None,
                    float(latency_s),
                    utterance_id,
                ),
            )

            # Learn confusion pairs ONLY from clean train clips (no val leak, no dark-frame noise!)
            if personal_m and split == "train" and row["capture_tier"] == "clean":
                self._upsert_confusions(conn, personal_m.confusion_pairs)

            return {
                "utterance_id": utterance_id,
                "split": split,
                "capture_tier": row["capture_tier"],
                "word_accuracy": personal_m.word_accuracy if personal_m else None,
                "cer": personal_m.cer if personal_m else None,
                "confusion_pairs": personal_m.confusion_pairs if personal_m else [],
            }

    def apply_user_correction(self, utterance_id: str, corrected_text: str) -> Optional[Dict[str, Any]]:
        """Update ground truth when the user edits an STT/lip typo and recompute metrics."""
        cleaned = corrected_text.strip()
        if not cleaned:
            return None

        with self._connect() as conn:
            row = conn.execute(
                "SELECT stt_text, lip_pred_personal, lip_pred_stock, split, capture_tier FROM utterances WHERE id = ?",
                (utterance_id,),
            ).fetchone()
            if row is None:
                return None

            was_edited = 1 if cleaned.lower() != (row["stt_text"] or "").strip().lower() else 0
            lip_p = row["lip_pred_personal"] or ""
            lip_s = row["lip_pred_stock"] or ""

            personal_m = compute_alignment_metrics(cleaned, lip_p) if lip_p else None
            stock_m = compute_alignment_metrics(cleaned, lip_s) if lip_s else None

            conn.execute(
                """
                UPDATE utterances
                SET ground_truth_text = ?,
                    stt_was_edited = ?,
                    lip_word_acc_personal = COALESCE(?, lip_word_acc_personal),
                    lip_word_acc_stock = COALESCE(?, lip_word_acc_stock),
                    lip_cer_personal = COALESCE(?, lip_cer_personal)
                WHERE id = ?
                """,
                (
                    cleaned,
                    was_edited,
                    personal_m.word_accuracy if personal_m else None,
                    stock_m.word_accuracy if stock_m else None,
                    personal_m.cer if personal_m else None,
                    utterance_id,
                ),
            )
            if personal_m and row["split"] == "train" and row["capture_tier"] == "clean":
                self._upsert_confusions(conn, personal_m.confusion_pairs)

            return {
                "utterance_id": utterance_id,
                "ground_truth_text": cleaned,
                "stt_was_edited": bool(was_edited),
                "word_accuracy": personal_m.word_accuracy if personal_m else None,
            }

    def find_idle_unreported_sessions(
        self,
        idle_minutes: int = 30,
        now_dt: Optional[datetime] = None,
    ) -> List[str]:
        """Return session IDs with >=1 utterance that have been idle for `idle_minutes`."""
        ref = now_dt or datetime.now(timezone.utc)
        cutoff = (ref - timedelta(minutes=idle_minutes)).isoformat()
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT s.session_id
                FROM sessions s
                WHERE s.report_sent_at IS NULL
                  AND s.last_activity_at <= ?
                  AND EXISTS (SELECT 1 FROM utterances u WHERE u.session_id = s.session_id)
                ORDER BY s.last_activity_at ASC
                """,
                (cutoff,),
            ).fetchall()
            return [r["session_id"] for r in rows]

    def mark_session_reported(self, session_id: str, now_dt: Optional[datetime] = None) -> None:
        now_iso = (now_dt or datetime.now(timezone.utc)).isoformat()
        with self._connect() as conn:
            conn.execute(
                "UPDATE sessions SET report_sent_at = ? WHERE session_id = ?",
                (now_iso, session_id),
            )

    def get_session_summary(self, session_id: str) -> Optional[Dict[str, Any]]:
        """Aggregate Model-vs-Input metrics for a single completed usage session."""
        with self._connect() as conn:
            sess = conn.execute(
                "SELECT session_id, started_at, last_activity_at FROM sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            if sess is None:
                return None

            stats = self._aggregate_window(conn, where_sql="session_id = ?", params=(session_id,))
            rows = conn.execute(
                """
                SELECT mode, capture_tier, ground_truth_text, lip_pred_personal,
                       lip_word_acc_personal, visible_ratio, avg_brightness, stt_was_edited
                FROM utterances
                WHERE session_id = ?
                ORDER BY created_at ASC
                """,
                (session_id,),
            ).fetchall()

        return {
            "session_id": sess["session_id"],
            "started_at": sess["started_at"],
            "last_activity_at": sess["last_activity_at"],
            **stats,
            "utterances": [dict(r) for r in rows],
        }

    def has_daily_report_been_sent(self, report_date: str) -> bool:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT 1 FROM daily_reports_sent WHERE report_date = ?", (report_date,)
            ).fetchone()
            return row is not None

    def mark_daily_report_sent(self, report_date: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO daily_reports_sent (report_date, sent_at) VALUES (?, ?)",
                (report_date, datetime.now(timezone.utc).isoformat()),
            )

    def get_top_confusions(self, limit: int = 12) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT predicted_word, truth_word, count, last_seen
                FROM confusions
                ORDER BY count DESC, last_seen DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]

    def build_personal_confusion_hint(self, limit: int = 10) -> str:
        items = self.get_top_confusions(limit=limit)
        if not items:
            return ""
        pairs = ", ".join(f"'{it['predicted_word']}'->'{it['truth_word']}'" for it in items)
        return (
            "Speaker profile: Indian-origin English speaker. Recent lip-only homophene confusions "
            f"corrected by this speaker (use only when visually plausible): {pairs}."
        )

    @staticmethod
    def _aggregate_window(
        conn: sqlite3.Connection,
        where_sql: str = "1=1",
        params: Tuple[Any, ...] = (),
    ) -> Dict[str, Any]:
        """Compute clean-vs-degraded stratified accuracy & capture health for any time/session window."""
        total = conn.execute(f"SELECT COUNT(*) FROM utterances WHERE {where_sql}", params).fetchone()[0]

        def _query_bucket(extra_sql: str) -> Dict[str, Any]:
            r = conn.execute(
                f"""
                SELECT COUNT(*) AS n,
                       AVG(lip_word_acc_personal) AS acc,
                       AVG(lip_word_acc_stock) AS stock_acc,
                       AVG(1.0 - lip_cer_personal) AS char_acc
                FROM utterances
                WHERE {where_sql} AND {extra_sql} AND lip_word_acc_personal IS NOT NULL
                """,
                params,
            ).fetchone()
            n = int(r["n"] or 0)
            acc = round((r["acc"] or 0.0) * 100.0, 1) if n else None
            stock = round((r["stock_acc"] or 0.0) * 100.0, 1) if (n and r["stock_acc"] is not None) else None
            lift = round(acc - stock, 1) if (acc is not None and stock is not None) else None
            return {
                "samples": n,
                "word_accuracy_pct": acc,
                "char_accuracy_pct": round((r["char_acc"] or 0.0) * 100.0, 1) if n else None,
                "stock_word_accuracy_pct": stock,
                "personalization_lift_pct": lift,
            }

        clean_all = _query_bucket("capture_tier = 'clean'")
        degraded_all = _query_bucket("capture_tier = 'degraded'")
        health = conn.execute(
            f"""
            SELECT AVG(visible_ratio) AS avg_vis,
                   AVG(avg_brightness) AS avg_bright,
                   AVG(stt_was_edited) AS stt_edit_rate,
                   AVG(CASE WHEN latency_s > 0 THEN latency_s END) AS avg_latency,
                   SUM(CASE WHEN capture_tier = 'clean' THEN 1 ELSE 0 END) AS clean_n,
                   SUM(CASE WHEN capture_tier = 'degraded' THEN 1 ELSE 0 END) AS degraded_n
            FROM utterances
            WHERE {where_sql}
            """,
            params,
        ).fetchone()

        return {
            "total_utterances": total,
            "clean_input_accuracy": clean_all,
            "degraded_input_accuracy": degraded_all,
            "capture_health": {
                "clean_clips": int(health["clean_n"] or 0),
                "degraded_clips": int(health["degraded_n"] or 0),
                "clean_rate_pct": round((int(health["clean_n"] or 0) / max(total, 1)) * 100.0, 1) if total else 0.0,
                "avg_lip_visibility_pct": round((health["avg_vis"] or 0.0) * 100.0, 1),
                "avg_mouth_brightness": round(health["avg_bright"] or 0.0, 1),
                "stt_edit_rate_pct": round((health["stt_edit_rate"] or 0.0) * 100.0, 1),
                "avg_lip_latency_s": round(health["avg_latency"] or 0.0, 2),
            },
        }

    def get_metrics_summary(self, recent_days: int = 1) -> Dict[str, Any]:
        """Compute All-Time, Daily (last 24h), and Clean-vs-Degraded metrics."""
        now = datetime.now(timezone.utc)
        cutoff_24h = (now - timedelta(days=recent_days)).isoformat()
        cutoff_7d = (now - timedelta(days=7)).isoformat()

        with self._connect() as conn:
            overall = self._aggregate_window(conn)
            daily = self._aggregate_window(conn, where_sql="created_at >= ?", params=(cutoff_24h,))
            rolling_7d = self._aggregate_window(conn, where_sql="created_at >= ?", params=(cutoff_7d,))

            # Held-out Voiced Lip-Only (clean inputs only for honest Model Accuracy + total val)
            voiced_val = conn.execute(
                """
                SELECT COUNT(*) AS n,
                       AVG(lip_word_acc_personal) AS acc,
                       AVG(lip_word_acc_stock) AS stock_acc,
                       AVG(1.0 - lip_cer_personal) AS char_acc
                FROM utterances
                WHERE split = 'val' AND mode = 'voiced_shadow'
                  AND capture_tier = 'clean' AND lip_word_acc_personal IS NOT NULL
                """
            ).fetchone()

            # Held-out True-Silent (daily + cumulative; clean inputs for pure model score)
            silent_val = conn.execute(
                """
                SELECT COUNT(*) AS n,
                       AVG(lip_word_acc_personal) AS acc,
                       AVG(1.0 - lip_cer_personal) AS char_acc
                FROM utterances
                WHERE split = 'val' AND mode IN ('silent_checkin', 'silent_live')
                  AND capture_tier = 'clean' AND lip_word_acc_personal IS NOT NULL
                """
            ).fetchone()

            silent_today = conn.execute(
                """
                SELECT COUNT(*) AS n, AVG(lip_word_acc_personal) AS acc
                FROM utterances
                WHERE created_at >= ? AND mode IN ('silent_checkin', 'silent_live')
                  AND capture_tier = 'clean' AND lip_word_acc_personal IS NOT NULL
                """,
                (cutoff_24h,),
            ).fetchone()

            recent_rows = conn.execute(
                """
                SELECT id, session_id, created_at, mode, split, capture_tier, ground_truth_text,
                       lip_pred_personal, lip_word_acc_personal, visible_ratio
                FROM utterances
                ORDER BY created_at DESC
                LIMIT 15
                """
            ).fetchall()

            sent_milestones = [
                dict(r)
                for r in conn.execute(
                    "SELECT metric_name, threshold_pct, achieved_pct, sample_count, sent_at FROM milestones_sent"
                ).fetchall()
            ]

        voiced_acc_pct = round((voiced_val["acc"] or 0.0) * 100.0, 1) if voiced_val["n"] else None
        silent_acc_pct = round((silent_val["acc"] or 0.0) * 100.0, 1) if silent_val["n"] else None
        voiced_stock_pct = (
            round((voiced_val["stock_acc"] or 0.0) * 100.0, 1)
            if voiced_val["stock_acc"] is not None
            else None
        )
        lift_pct = (
            round(voiced_acc_pct - voiced_stock_pct, 1)
            if (voiced_acc_pct is not None and voiced_stock_pct is not None)
            else None
        )
        voiced_to_silent_gap = (
            round(voiced_acc_pct - silent_acc_pct, 1)
            if (voiced_acc_pct is not None and silent_acc_pct is not None)
            else None
        )

        return {
            "total_utterances": overall["total_utterances"],
            "utterances_last_24h": daily["total_utterances"],
            "voiced_lip_only": {
                "val_samples": int(voiced_val["n"] or 0),
                "word_accuracy_pct": voiced_acc_pct,
                "char_accuracy_pct": round((voiced_val["char_acc"] or 0.0) * 100.0, 1)
                if voiced_val["n"]
                else None,
                "stock_word_accuracy_pct": voiced_stock_pct,
                "personalization_lift_pct": lift_pct,
            },
            "true_silent": {
                "val_samples": int(silent_val["n"] or 0),
                "word_accuracy_pct": silent_acc_pct,
                "char_accuracy_pct": round((silent_val["char_acc"] or 0.0) * 100.0, 1)
                if silent_val["n"]
                else None,
                "today_samples": int(silent_today["n"] or 0),
                "today_word_accuracy_pct": round((silent_today["acc"] or 0.0) * 100.0, 1)
                if silent_today["n"]
                else None,
            },
            "voiced_to_silent_gap_pct": voiced_to_silent_gap,
            "model_vs_input": {
                "clean_input_all_time": overall["clean_input_accuracy"],
                "degraded_input_all_time": overall["degraded_input_accuracy"],
                "clean_input_today": daily["clean_input_accuracy"],
                "degraded_input_today": daily["degraded_input_accuracy"],
                "rolling_7d_clean": rolling_7d["clean_input_accuracy"],
            },
            "capture_health": overall["capture_health"],
            "capture_health_today": daily["capture_health"],
            "top_confusions": self.get_top_confusions(limit=10),
            "milestones_sent": sent_milestones,
            "recent_utterances": [dict(r) for r in recent_rows],
        }

    def check_new_milestones(
        self,
        min_val_samples: int = 15,
        thresholds: Tuple[int, ...] = MILESTONE_THRESHOLDS_PCT,
    ) -> List[MilestoneHit]:
        """Detect newly crossed held-out CLEAN-INPUT milestones (90/95/98/99%) not yet alerted."""
        summary = self.get_metrics_summary()
        candidates = [
            ("voiced_lip_only", summary["voiced_lip_only"]),
            ("true_silent", summary["true_silent"]),
        ]
        newly_hit: List[MilestoneHit] = []
        now = datetime.now(timezone.utc).isoformat()

        with self._connect() as conn:
            existing = {
                (r["metric_name"], r["threshold_pct"])
                for r in conn.execute("SELECT metric_name, threshold_pct FROM milestones_sent").fetchall()
            }
            for metric_name, bucket in candidates:
                n = int(bucket["val_samples"] or 0)
                acc = bucket["word_accuracy_pct"]
                if n < min_val_samples or acc is None:
                    continue
                for thr in thresholds:
                    if acc >= thr and (metric_name, thr) not in existing:
                        conn.execute(
                            """
                            INSERT INTO milestones_sent (metric_name, threshold_pct, achieved_pct, sample_count, sent_at)
                            VALUES (?, ?, ?, ?, ?)
                            """,
                            (metric_name, thr, float(acc), n, now),
                        )
                        newly_hit.append(
                            MilestoneHit(
                                metric_name=metric_name,
                                threshold_pct=thr,
                                achieved_pct=float(acc),
                                sample_count=n,
                            )
                        )
        return newly_hit

    @staticmethod
    def _upsert_confusions(conn: sqlite3.Connection, pairs: List[Tuple[str, str]]) -> None:
        now = datetime.now(timezone.utc).isoformat()
        for pred, truth in pairs:
            if not pred or not truth or pred == truth:
                continue
            conn.execute(
                """
                INSERT INTO confusions (predicted_word, truth_word, count, last_seen)
                VALUES (?, ?, 1, ?)
                ON CONFLICT(predicted_word, truth_word)
                DO UPDATE SET count = count + 1, last_seen = excluded.last_seen
                """,
                (pred, truth, now),
            )
