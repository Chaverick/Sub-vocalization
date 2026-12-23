// Quiet Voice (Sub-vocalization) Cloudflare Worker API
// Pairs with GitHub Pages frontend + GitHub Actions Gmail Reporter ($0/mo stack!)

import {
  applyUserCorrection,
  buildConfusionHint,
  checkNewMilestones,
  getMetricsSummary,
  getPendingIdleSessions,
  insertUtterance,
  recordLipEvaluation,
} from "./db";
import { CALIBRATION_DRILLS, Env } from "./env";
import { lipReadVideoWithGemini, transcribeAudioWithGemini } from "./gemini";

function corsHeaders(request: Request, env: Env): Record<string, string> {
  const origin = request.headers.get("Origin") || "";
  const allowed = (env.ALLOWED_ORIGINS || "https://chaverick.github.io")
    .split(",")
    .map((s) => s.trim())
    .filter(Boolean);
  const allowOrigin =
    allowed.includes("*") || (origin && allowed.includes(origin))
      ? origin || "*"
      : allowed[0] || "*";

  return {
    "Access-Control-Allow-Origin": allowOrigin,
    "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
    "Access-Control-Allow-Headers": "Content-Type, X-App-Passcode",
    Vary: "Origin",
  };
}

function jsonResponse(
  data: unknown,
  status: number,
  request: Request,
  env: Env
): Response {
  return new Response(JSON.stringify(data), {
    status,
    headers: {
      "Content-Type": "application/json",
      ...corsHeaders(request, env),
    },
  });
}

function isAuthorized(request: Request, env: Env): boolean {
  const expected = (env.APP_PASSCODE || "").trim();
  if (!expected) return true;
  const provided = (request.headers.get("X-App-Passcode") || "").trim();
  if (provided.length !== expected.length) return false;
  let diff = 0;
  for (let i = 0; i < expected.length; i++) {
    diff |= provided.charCodeAt(i) ^ expected.charCodeAt(i);
  }
  return diff === 0;
}

async function dispatchGitHubReport(
  env: Env,
  eventType: string,
  clientPayload: Record<string, unknown>
): Promise<boolean> {
  const repo = (env.GITHUB_DISPATCH_REPO || "").trim();
  const token = (env.GITHUB_DISPATCH_TOKEN || "").trim();
  if (!repo || !token) return false;
  const resp = await fetch(`https://api.github.com/repos/${repo}/dispatches`, {
    method: "POST",
    headers: {
      Authorization: `Bearer ${token}`,
      Accept: "application/vnd.github+json",
      "User-Agent": "subvocalization-worker",
      "Content-Type": "application/json",
    },
    body: JSON.stringify({ event_type: eventType, client_payload: clientPayload }),
  });
  return resp.ok;
}

export default {
  async fetch(request: Request, env: Env, ctx: ExecutionContext): Promise<Response> {
    if (request.method === "OPTIONS") {
      return new Response(null, { status: 204, headers: corsHeaders(request, env) });
    }

    const url = new URL(request.url);
    const path = url.pathname;
    const model = env.GEMINI_MODEL || "gemini-3-flash-preview";
    const targetFps = Number(env.LIP_TARGET_FPS || "15");
    const idleMinutes = Number(env.SESSION_IDLE_MINUTES || "30");
    const minValSamples = Number(env.MIN_VAL_SAMPLES || "15");

    if (path === "/api/health" && request.method === "GET") {
      return jsonResponse(
        {
          status: "ok",
          auth_required: Boolean((env.APP_PASSCODE || "").trim()),
          stt_backend: `gemini:${model}`,
          lip_backend: `gemini:${model}@${targetFps}fps`,
          smtp_configured: Boolean((env.GITHUB_DISPATCH_TOKEN || "").trim()),
        },
        200,
        request,
        env
      );
    }

    if (!isAuthorized(request, env)) {
      return jsonResponse({ error: "Invalid or missing passcode." }, 401, request, env);
    }

    if (path === "/api/auth/check" && request.method === "GET") {
      return jsonResponse({ ok: true }, 200, request, env);
    }

    if (path === "/api/drills" && request.method === "GET") {
      return jsonResponse({ drills: CALIBRATION_DRILLS }, 200, request, env);
    }

    if (path === "/api/metrics" && request.method === "GET") {
      return jsonResponse(await getMetricsSummary(env.DB), 200, request, env);
    }

    if (path === "/api/utterance" && request.method === "POST") {
      if (!env.GEMINI_API_KEY) {
        return jsonResponse({ error: "GEMINI_API_KEY secret is not configured on Worker." }, 500, request, env);
      }
      const form = await request.formData();
      const mode = String(form.get("mode") || "voiced_shadow");
      const visibleRatio = Number(form.get("visible_ratio") || "1.0");
      const avgBrightness = Number(form.get("avg_brightness") || "90.0");
      const durationS = Number(form.get("duration_s") || "2.0");
      const expectedPrompt = String(form.get("expected_prompt") || "");
      const language = String(form.get("language") || "en");

      const videoFile = form.get("video");
      if (!(videoFile instanceof File)) {
        return jsonResponse({ error: "Missing video upload." }, 400, request, env);
      }
      const videoBytes = new Uint8Array(await videoFile.arrayBuffer());
      const videoMime = videoFile.type || "video/webm";

      const utteranceId = crypto.randomUUID().replace(/-/g, "").slice(0, 12);
      const apiKey = env.GEMINI_API_KEY;

      const runLipShadow = async () => {
        if (visibleRatio < 0.4) {
          return { readable: false, text: "", reason: "lips_not_visible", eval: null, milestone_alerts: [] };
        }
        const t0 = Date.now();
        const hint = await buildConfusionHint(env.DB);
        const lipRes = await lipReadVideoWithGemini(apiKey, model, videoBytes, videoMime, targetFps, hint);
        const latencyS = (Date.now() - t0) / 1000;
        const evalRes = await recordLipEvaluation(env.DB, utteranceId, lipRes.readable ? lipRes.text : "", latencyS);
        const hits = await checkNewMilestones(env.DB, minValSamples);
        for (const hit of hits) {
          await dispatchGitHubReport(env, "milestone-hit", { milestone: hit });
        }
        return { ...lipRes, eval: evalRes, milestone_alerts: hits };
      };

      if (mode === "voiced_shadow") {
        const audioFile = form.get("audio");
        let sttText = "";
        if (audioFile instanceof File) {
          const audioBytes = new Uint8Array(await audioFile.arrayBuffer());
          sttText = await transcribeAudioWithGemini(
            apiKey,
            model,
            audioBytes,
            audioFile.type || "audio/webm",
            language
          );
        }
        const meta = await insertUtterance(env.DB, {
          id: utteranceId,
          mode,
          sttText,
          groundTruthText: expectedPrompt || sttText,
          visibleRatio,
          avgBrightness,
          durationS,
          idleMinutes,
        });
        ctx.waitUntil(runLipShadow());
        return jsonResponse(
          {
            utterance_id: utteranceId,
            mode,
            split: meta.split,
            capture_tier: meta.captureTier,
            text: sttText,
            readable: Boolean(sttText),
            shadow_eval: "queued",
          },
          200,
          request,
          env
        );
      }

      // Silent Check-In or Silent Live Mode
      const meta = await insertUtterance(env.DB, {
        id: utteranceId,
        mode,
        sttText: "",
        groundTruthText: expectedPrompt,
        visibleRatio,
        avgBrightness,
        durationS,
        idleMinutes,
      });
      const lipOut = await runLipShadow();
      return jsonResponse(
        {
          utterance_id: utteranceId,
          mode,
          split: meta.split,
          capture_tier: meta.captureTier,
          text: lipOut.text,
          readable: lipOut.readable,
          reason: lipOut.reason,
          eval: lipOut.eval,
          milestone_alerts: lipOut.milestone_alerts || [],
        },
        200,
        request,
        env
      );
    }

    const correctMatch = path.match(/^\/api\/utterance\/([a-zA-Z0-9_-]+)\/correct$/);
    if (correctMatch && request.method === "POST") {
      const body = (await request.json()) as { corrected_text?: string };
      const updated = await applyUserCorrection(env.DB, correctMatch[1], body.corrected_text || "");
      if (!updated) return jsonResponse({ error: "Utterance not found." }, 404, request, env);
      const hits = await checkNewMilestones(env.DB, minValSamples);
      for (const hit of hits) {
        ctx.waitUntil(dispatchGitHubReport(env, "milestone-hit", { milestone: hit }));
      }
      return jsonResponse({ ...updated, milestone_alerts: hits }, 200, request, env);
    }

    if (path === "/api/report/send" && request.method === "POST") {
      const ok = await dispatchGitHubReport(env, "manual-daily-report", { force_send: true });
      return jsonResponse(
        {
          delivered: ok,
          to: ok ? "GitHub Actions Gmail workflow triggered" : "Configure GITHUB_DISPATCH_TOKEN secret",
        },
        200,
        request,
        env
      );
    }

    if (path === "/api/reports/pending" && request.method === "GET") {
      const sessions = await getPendingIdleSessions(env.DB, idleMinutes);
      const summary = await getMetricsSummary(env.DB);
      return jsonResponse({ pending_sessions: sessions, summary }, 200, request, env);
    }

    if (path === "/api/reports/mark-sent" && request.method === "POST") {
      const body = (await request.json()) as { session_ids?: string[]; daily_date?: string };
      const nowIso = new Date().toISOString();
      for (const sid of body.session_ids || []) {
        await env.DB.prepare(`UPDATE sessions SET report_sent_at = ? WHERE session_id = ?`)
          .bind(nowIso, sid)
          .run();
      }
      if (body.daily_date) {
        await env.DB.prepare(`INSERT OR REPLACE INTO daily_reports_sent (report_date, sent_at) VALUES (?, ?)`)
          .bind(body.daily_date, nowIso)
          .run();
      }
      return jsonResponse({ ok: true }, 200, request, env);
    }

    return jsonResponse({ error: "Not found" }, 404, request, env);
  },
};
