// Cloudflare D1 SQLite data layer: sessions, Clean-vs-Degraded metrics, confusions & milestones.

import { MILESTONE_THRESHOLDS } from "./env";
import { assignSplit, classifyCaptureTier, computeAlignmentMetrics } from "./metrics";

export interface MilestoneHit {
  metric_name: "voiced_lip_only" | "true_silent";
  threshold_pct: number;
  achieved_pct: number;
  sample_count: number;
}

export async function getOrCreateSession(
  db: D1Database,
  nowIso: string,
  idleMinutes: number
): Promise<string> {
  const cutoffIso = new Date(Date.parse(nowIso) - idleMinutes * 60_000).toISOString();
  const existing = await db
    .prepare(
      `SELECT session_id FROM sessions
       WHERE report_sent_at IS NULL AND last_activity_at >= ?
       ORDER BY last_activity_at DESC LIMIT 1`
    )
    .bind(cutoffIso)
    .first<{ session_id: string }>();

  if (existing?.session_id) {
    await db
      .prepare(`UPDATE sessions SET last_activity_at = ? WHERE session_id = ?`)
      .bind(nowIso, existing.session_id)
      .run();
    return existing.session_id;
  }

  const sid = `sess_${crypto.randomUUID().replace(/-/g, "").slice(0, 10)}`;
  await db
    .prepare(`INSERT INTO sessions (session_id, started_at, last_activity_at) VALUES (?, ?, ?)`)
    .bind(sid, nowIso, nowIso)
    .run();
  return sid;
}

export async function insertUtterance(
  db: D1Database,
  params: {
    id: string;
    mode: string;
    sttText: string;
    groundTruthText: string;
    visibleRatio: number;
    avgBrightness: number;
    durationS: number;
    idleMinutes: number;
  }
): Promise<{ split: "train" | "val"; captureTier: "clean" | "degraded"; sessionId: string }> {
  const nowIso = new Date().toISOString();
  const split = params.mode === "silent_checkin" ? "val" : assignSplit(params.id);
  const captureTier = classifyCaptureTier(params.visibleRatio, params.avgBrightness);
  const sessionId = await getOrCreateSession(db, nowIso, params.idleMinutes);
  const truth = params.groundTruthText.trim() || params.sttText.trim();

  await db
    .prepare(
      `INSERT INTO utterances (
        id, session_id, created_at, mode, split, capture_tier,
        stt_text, ground_truth_text, visible_ratio, avg_brightness, duration_s
      ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`
    )
    .bind(
      params.id,
      sessionId,
      nowIso,
      params.mode,
      split,
      captureTier,
      params.sttText.trim(),
      truth,
      params.visibleRatio,
      params.avgBrightness,
      params.durationS
    )
    .run();

  return { split, captureTier, sessionId };
}

async function upsertConfusions(db: D1Database, pairs: Array<[string, string]>): Promise<void> {
  const nowIso = new Date().toISOString();
  for (const [pred, truth] of pairs) {
    if (!pred || !truth || pred === truth) continue;
    await db
      .prepare(
        `INSERT INTO confusions (predicted_word, truth_word, count, last_seen)
         VALUES (?, ?, 1, ?)
         ON CONFLICT(predicted_word, truth_word)
         DO UPDATE SET count = count + 1, last_seen = excluded.last_seen`
      )
      .bind(pred, truth, nowIso)
      .run();
  }
}

export async function recordLipEvaluation(
  db: D1Database,
  utteranceId: string,
  lipText: string,
  latencyS: number
): Promise<{ word_accuracy: number | null; cer: number | null } | null> {
  const row = await db
    .prepare(`SELECT ground_truth_text, split, capture_tier FROM utterances WHERE id = ?`)
    .bind(utteranceId)
    .first<{ ground_truth_text: string; split: string; capture_tier: string }>();
  if (!row) return null;

  const truth = row.ground_truth_text || "";
  const metrics = truth ? computeAlignmentMetrics(truth, lipText) : null;

  await db
    .prepare(
      `UPDATE utterances
       SET lip_pred_personal = ?,
           lip_word_acc_personal = ?,
           lip_cer_personal = ?,
           latency_s = ?
       WHERE id = ?`
    )
    .bind(
      lipText.trim(),
      metrics ? metrics.wordAccuracy : null,
      metrics ? metrics.cer : null,
      latencyS,
      utteranceId
    )
    .run();

  // Only learn from clean train clips (never leak val or dim-light noise!)
  if (metrics && row.split === "train" && row.capture_tier === "clean") {
    await upsertConfusions(db, metrics.confusionPairs);
  }

  return {
    word_accuracy: metrics ? metrics.wordAccuracy : null,
    cer: metrics ? metrics.cer : null,
  };
}

export async function applyUserCorrection(
  db: D1Database,
  utteranceId: string,
  correctedText: string
): Promise<Record<string, unknown> | null> {
  const cleaned = correctedText.trim();
  if (!cleaned) return null;
  const row = await db
    .prepare(`SELECT stt_text, lip_pred_personal, split, capture_tier FROM utterances WHERE id = ?`)
    .bind(utteranceId)
    .first<{ stt_text: string; lip_pred_personal: string; split: string; capture_tier: string }>();
  if (!row) return null;

  const wasEdited = cleaned.toLowerCase() !== (row.stt_text || "").trim().toLowerCase() ? 1 : 0;
  const metrics = row.lip_pred_personal ? computeAlignmentMetrics(cleaned, row.lip_pred_personal) : null;

  await db
    .prepare(
      `UPDATE utterances
       SET ground_truth_text = ?,
           stt_was_edited = ?,
           lip_word_acc_personal = COALESCE(?, lip_word_acc_personal),
           lip_cer_personal = COALESCE(?, lip_cer_personal)
       WHERE id = ?`
    )
    .bind(
      cleaned,
      wasEdited,
      metrics ? metrics.wordAccuracy : null,
      metrics ? metrics.cer : null,
      utteranceId
    )
    .run();

  if (metrics && row.split === "train" && row.capture_tier === "clean") {
    await upsertConfusions(db, metrics.confusionPairs);
  }

  return {
    utterance_id: utteranceId,
    ground_truth_text: cleaned,
    stt_was_edited: Boolean(wasEdited),
    word_accuracy: metrics ? metrics.wordAccuracy : null,
  };
}

export async function getTopConfusions(db: D1Database, limit = 10) {
  const res = await db
    .prepare(
      `SELECT predicted_word, truth_word, count, last_seen
       FROM confusions ORDER BY count DESC, last_seen DESC LIMIT ?`
    )
    .bind(limit)
    .all<{ predicted_word: string; truth_word: string; count: number; last_seen: string }>();
  return res.results || [];
}

export async function buildConfusionHint(db: D1Database): Promise<string> {
  const top = await getTopConfusions(db, 10);
  if (!top.length) return "";
  const pairs = top.map((c) => `'${c.predicted_word}'->'${c.truth_word}'`).join(", ");
  return `Speaker profile: Indian-origin English speaker. Recent lip-only homophene confusions corrected by this speaker (apply only when visually plausible): ${pairs}.`;
}

async function aggregateWindow(db: D1Database, whereSql: string, bindings: unknown[]) {
  const totalRow = await db
    .prepare(`SELECT COUNT(*) AS n FROM utterances WHERE ${whereSql}`)
    .bind(...bindings)
    .first<{ n: number }>();
  const total = Number(totalRow?.n || 0);

  const queryTier = async (tier: string) => {
    const r = await db
      .prepare(
        `SELECT COUNT(*) AS n, AVG(lip_word_acc_personal) AS acc, AVG(1.0 - lip_cer_personal) AS cacc
         FROM utterances
         WHERE ${whereSql} AND capture_tier = ? AND lip_word_acc_personal IS NOT NULL`
      )
      .bind(...bindings, tier)
      .first<{ n: number; acc: number | null; cacc: number | null }>();
    const n = Number(r?.n || 0);
    return {
      samples: n,
      word_accuracy_pct: n && r?.acc != null ? Number((r.acc * 100).toFixed(1)) : null,
      char_accuracy_pct: n && r?.cacc != null ? Number((r.cacc * 100).toFixed(1)) : null,
    };
  };

  const health = await db
    .prepare(
      `SELECT AVG(visible_ratio) AS avg_vis, AVG(avg_brightness) AS avg_bright,
              AVG(stt_was_edited) AS stt_edit, AVG(CASE WHEN latency_s > 0 THEN latency_s END) AS lat,
              SUM(CASE WHEN capture_tier = 'clean' THEN 1 ELSE 0 END) AS clean_n,
              SUM(CASE WHEN capture_tier = 'degraded' THEN 1 ELSE 0 END) AS deg_n
       FROM utterances WHERE ${whereSql}`
    )
    .bind(...bindings)
    .first<{
      avg_vis: number | null;
      avg_bright: number | null;
      stt_edit: number | null;
      lat: number | null;
      clean_n: number | null;
      deg_n: number | null;
    }>();

  const cleanN = Number(health?.clean_n || 0);
  const degN = Number(health?.deg_n || 0);
  return {
    total_utterances: total,
    clean_input_accuracy: await queryTier("clean"),
    degraded_input_accuracy: await queryTier("degraded"),
    capture_health: {
      clean_clips: cleanN,
      degraded_clips: degN,
      clean_rate_pct: total ? Number(((cleanN / total) * 100).toFixed(1)) : 0,
      avg_lip_visibility_pct: Number(((health?.avg_vis || 0) * 100).toFixed(1)),
      avg_mouth_brightness: Number((health?.avg_bright || 0).toFixed(1)),
      stt_edit_rate_pct: Number(((health?.stt_edit || 0) * 100).toFixed(1)),
      avg_lip_latency_s: Number((health?.lat || 0).toFixed(2)),
    },
  };
}

export async function getMetricsSummary(db: D1Database) {
  const now = Date.now();
  const cutoff24h = new Date(now - 24 * 3600_000).toISOString();
  const cutoff7d = new Date(now - 7 * 24 * 3600_000).toISOString();

  const overall = await aggregateWindow(db, "1=1", []);
  const daily = await aggregateWindow(db, "created_at >= ?", [cutoff24h]);
  const rolling7d = await aggregateWindow(db, "created_at >= ?", [cutoff7d]);

  const voicedVal = await db
    .prepare(
      `SELECT COUNT(*) AS n, AVG(lip_word_acc_personal) AS acc, AVG(1.0 - lip_cer_personal) AS cacc
       FROM utterances
       WHERE split = 'val' AND mode = 'voiced_shadow' AND capture_tier = 'clean' AND lip_word_acc_personal IS NOT NULL`
    )
    .first<{ n: number; acc: number | null; cacc: number | null }>();

  const silentVal = await db
    .prepare(
      `SELECT COUNT(*) AS n, AVG(lip_word_acc_personal) AS acc, AVG(1.0 - lip_cer_personal) AS cacc
       FROM utterances
       WHERE split = 'val' AND mode IN ('silent_checkin', 'silent_live') AND capture_tier = 'clean' AND lip_word_acc_personal IS NOT NULL`
    )
    .first<{ n: number; acc: number | null; cacc: number | null }>();

  const milestones = await db
    .prepare(`SELECT metric_name, threshold_pct, achieved_pct, sample_count, sent_at FROM milestones_sent`)
    .all();

  const vAcc = voicedVal?.n && voicedVal.acc != null ? Number((voicedVal.acc * 100).toFixed(1)) : null;
  const sAcc = silentVal?.n && silentVal.acc != null ? Number((silentVal.acc * 100).toFixed(1)) : null;

  return {
    total_utterances: overall.total_utterances,
    utterances_last_24h: daily.total_utterances,
    voiced_lip_only: {
      val_samples: Number(voicedVal?.n || 0),
      word_accuracy_pct: vAcc,
      char_accuracy_pct: voicedVal?.n && voicedVal.cacc != null ? Number((voicedVal.cacc * 100).toFixed(1)) : null,
    },
    true_silent: {
      val_samples: Number(silentVal?.n || 0),
      word_accuracy_pct: sAcc,
      char_accuracy_pct: silentVal?.n && silentVal.cacc != null ? Number((silentVal.cacc * 100).toFixed(1)) : null,
    },
    voiced_to_silent_gap_pct: vAcc != null && sAcc != null ? Number((vAcc - sAcc).toFixed(1)) : null,
    model_vs_input: {
      clean_input_all_time: overall.clean_input_accuracy,
      degraded_input_all_time: overall.degraded_input_accuracy,
      clean_input_today: daily.clean_input_accuracy,
      degraded_input_today: daily.degraded_input_accuracy,
      rolling_7d_clean: rolling7d.clean_input_accuracy,
    },
    capture_health: overall.capture_health,
    capture_health_today: daily.capture_health,
    top_confusions: await getTopConfusions(db, 10),
    milestones_sent: milestones.results || [],
  };
}

export async function checkNewMilestones(
  db: D1Database,
  minValSamples: number
): Promise<MilestoneHit[]> {
  const summary = await getMetricsSummary(db);
  const existingRows = await db
    .prepare(`SELECT metric_name, threshold_pct FROM milestones_sent`)
    .all<{ metric_name: string; threshold_pct: number }>();
  const existing = new Set(
    (existingRows.results || []).map((r) => `${r.metric_name}:${r.threshold_pct}`)
  );

  const candidates: Array<["voiced_lip_only" | "true_silent", number, number | null]> = [
    ["voiced_lip_only", summary.voiced_lip_only.val_samples, summary.voiced_lip_only.word_accuracy_pct],
    ["true_silent", summary.true_silent.val_samples, summary.true_silent.word_accuracy_pct],
  ];

  const hits: MilestoneHit[] = [];
  const nowIso = new Date().toISOString();
  for (const [metricName, n, acc] of candidates) {
    if (n < minValSamples || acc == null) continue;
    for (const thr of MILESTONE_THRESHOLDS) {
      if (acc >= thr && !existing.has(`${metricName}:${thr}`)) {
        await db
          .prepare(
            `INSERT INTO milestones_sent (metric_name, threshold_pct, achieved_pct, sample_count, sent_at)
             VALUES (?, ?, ?, ?, ?)`
          )
          .bind(metricName, thr, acc, n, nowIso)
          .run();
        hits.push({ metric_name: metricName, threshold_pct: thr, achieved_pct: acc, sample_count: n });
      }
    }
  }
  return hits;
}

export async function getPendingIdleSessions(db: D1Database, idleMinutes: number) {
  const cutoffIso = new Date(Date.now() - idleMinutes * 60_000).toISOString();
  const sessRows = await db
    .prepare(
      `SELECT s.session_id, s.started_at, s.last_activity_at
       FROM sessions s
       WHERE s.report_sent_at IS NULL
         AND s.last_activity_at <= ?
         AND EXISTS (SELECT 1 FROM utterances u WHERE u.session_id = s.session_id)
       ORDER BY s.last_activity_at ASC`
    )
    .bind(cutoffIso)
    .all<{ session_id: string; started_at: string; last_activity_at: string }>();

  const out = [];
  for (const s of sessRows.results || []) {
    const stats = await aggregateWindow(db, "session_id = ?", [s.session_id]);
    const utts = await db
      .prepare(
        `SELECT mode, capture_tier, ground_truth_text, lip_pred_personal,
                lip_word_acc_personal, visible_ratio, avg_brightness, stt_was_edited
         FROM utterances WHERE session_id = ? ORDER BY created_at ASC`
      )
      .bind(s.session_id)
      .all();
    out.push({
      session_id: s.session_id,
      started_at: s.started_at,
      last_activity_at: s.last_activity_at,
      ...stats,
      utterances: utts.results || [],
    });
  }
  return out;
}
