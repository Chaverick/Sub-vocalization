// Quiet Voice (Sub-vocalization) — Calm Still-Rhythm Web App & Chrome Side Panel Controller
// Features:
//  - Hosted on GitHub Pages + Cloudflare Worker/D1 + GitHub Actions Gmail ($0/mo stack)
//  - Optional Passcode lock (X-App-Passcode) for private workspace security
//  - Document Picture-in-Picture "Mini-window" (floats over Slack/ChatGPT/any app!)
//  - 25 FPS Dual-View [FACE | LIPS 2x] capture with LipGuard & 0.4s post-release tail
//  - Shadow Mode (instant Voice STT + background lip eval) + Inline typo correction feedback
//  - Plain-English Progress view (Clean vs. Degraded Model-vs-Input Attribution + Milestones)

const IS_EXTENSION = typeof chrome !== "undefined" && Boolean(chrome.runtime?.id);
const IS_GITHUB_PAGES = window.location.hostname.endsWith(".github.io");
const USES_EXTERNAL_API = IS_EXTENSION || IS_GITHUB_PAGES || !window.location.protocol.startsWith("http");

function resolveInitialApiBase() {
  try {
    const params = new URLSearchParams(window.location.search);
    const fromQuery = (params.get("api") || "").trim().replace(/\/+$/, "");
    if (fromQuery) {
      localStorage.setItem("quietvoice:api_base", fromQuery);
      return fromQuery;
    }
  } catch {}
  if (USES_EXTERNAL_API) {
    const saved = (localStorage.getItem("quietvoice:api_base") || "").trim().replace(/\/+$/, "");
    if (saved) return saved;
    return IS_GITHUB_PAGES ? "" : "http://127.0.0.1:8765";
  }
  return window.location.origin;
}

let API_BASE = resolveInitialApiBase();

const POST_RELEASE_TAIL_MS = 400;
const CLEAN_MIN_VIS = 0.85;
const CLEAN_MIN_BRIGHT = 55;

const $ = (id) => document.getElementById(id);

let mediaStream = null;
let videoRecorder = null;
let audioRecorder = null;
let videoChunks = [];
let audioChunks = [];
let isRecording = false;
let recordStartTs = 0;
let activeMode = "voiced_shadow";
let currentCaptureMode = "voiced_shadow";
let activeExpectedPrompt = "";
let lastUtteranceId = null;
let lastSavedText = "";
let drills = [];
let drillIdx = 0;
let drillTimer = null;

let frameStats = { total: 0, visible: 0, brightnessSum: 0 };
let latestLipVisible = false;
let latestBrightness = 0;
let latestFailureReason = "Camera initializing";
let lastFaceBox = null;
const faceDetector =
  typeof window.FaceDetector === "function" ? new window.FaceDetector({ fastMode: true }) : null;

let pipWindow = null;

// --- Auth Helpers ---
function getPasscode() {
  return localStorage.getItem("quietvoice:passcode") || "";
}

async function apiFetch(path, options = {}) {
  if (!API_BASE) {
    $("workerSetupCard").classList.remove("hidden");
    throw new Error("Connect your Cloudflare Worker above first");
  }
  const headers = new Headers(options.headers || {});
  const code = getPasscode();
  if (code) headers.set("X-App-Passcode", code);
  const resp = await fetch(`${API_BASE}${path}`, { ...options, headers });
  if (resp.status === 401) {
    $("authGate").classList.remove("hidden");
    throw new Error("Passcode required");
  }
  return resp;
}

// --- Theme Toggle ---
$("themeBtn").addEventListener("click", () => {
  const cur = document.documentElement.getAttribute("data-theme") === "dark" ? "dark" : "light";
  const next = cur === "dark" ? "light" : "dark";
  document.documentElement.setAttribute("data-theme", next);
  try { localStorage.setItem("quietvoice:theme", next); } catch {}
});

// --- Navigation Tabs ---
document.querySelectorAll(".tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".view").forEach((v) => v.classList.remove("active"));
    btn.classList.add("active");
    $(`view-${btn.dataset.tab}`).classList.add("active");
    if (btn.dataset.tab === "progress") refreshMetrics();
  });
});

// --- Capture Mode Switch ---
document.querySelectorAll(".mode-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    activeMode = btn.dataset.mode;
    document.querySelectorAll(".mode-btn").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    updateHeroCopy();
  });
});

function updateHeroCopy() {
  const dot = $("liveDot");
  if (!mediaStream) {
    dot.className = "status-dot status-dot--muted";
    $("statusKicker").textContent = "Allow camera & mic to begin";
    return;
  }
  if (!latestLipVisible) {
    dot.className = "status-dot status-dot--warn";
    $("statusKicker").textContent = latestFailureReason;
    $("heroHeadline").textContent = "Can't see your lips right now.";
    $("heroSubline").textContent = "Adjust your framing or light so the model never has to guess.";
    syncPipUI();
    return;
  }
  if (isRecording) {
    dot.className = "status-dot status-dot--rec";
    $("statusKicker").textContent =
      currentCaptureMode === "voiced_shadow" ? "Listening · Learning your lips" : "Watching · Silent mode";
    $("heroHeadline").textContent =
      currentCaptureMode === "voiced_shadow" ? "Go ahead — speak naturally." : "Mouth your words quietly.";
    $("heroSubline").textContent = "Press Stop when done (we capture 0.4s at the end for your final syllable).";
    syncPipUI();
    return;
  }
  const cleanLight = latestBrightness >= CLEAN_MIN_BRIGHT;
  dot.className = cleanLight ? "status-dot status-dot--ok" : "status-dot status-dot--warn";
  $("statusKicker").textContent = cleanLight
    ? "Lips visible · Clear desk light"
    : "Lips visible · Dim light (degraded tier)";
  $("heroHeadline").textContent =
    activeMode === "voiced_shadow" ? "Speak softly. We're learning your lips." : "Ready for silent speech.";
  $("heroSubline").textContent =
    activeMode === "voiced_shadow"
      ? "Talk naturally for now — every phrase quietly trains your personal lip model in the background."
      : "Zero sound needed. Mouth a full sentence and we'll copy it straight to your clipboard.";
  syncPipUI();
}

// --- Server Health, Auth & Drills ---
async function initBackend() {
  if (IS_EXTENSION) {
    $("insertBtn").classList.remove("hidden");
  }
  if (USES_EXTERNAL_API) {
    $("serverUrlRow").classList.remove("hidden");
    $("serverUrlInput").value = API_BASE;
  }
  if (!API_BASE) {
    $("workerSetupCard").classList.remove("hidden");
    $("statusKicker").textContent = "Connect your Cloudflare Worker";
    $("backendInfo").textContent = "Paste your Worker URL to connect";
    $("smtpBadge").textContent = "Not connected";
    return;
  }
  $("workerSetupCard").classList.add("hidden");
  try {
    const r = await fetch(`${API_BASE}/api/health`);
    const health = await r.json();
    $("backendInfo").textContent = `STT: ${health.stt_backend} · Lips: ${health.lip_backend}`;
    $("smtpBadge").textContent = health.smtp_configured ? "Email ready" : "Cron / Local";
    if (health.auth_required) {
      const check = await apiFetch("/api/auth/check").catch(() => null);
      if (!check || !check.ok) {
        $("authGate").classList.remove("hidden");
        return;
      }
    }
    await Promise.all([loadDrills(), refreshMetrics()]);
  } catch {
    $("statusKicker").textContent = "Worker unreachable";
    $("backendInfo").textContent = `Could not reach ${API_BASE}`;
    if (IS_GITHUB_PAGES) {
      $("workerSetupCard").classList.remove("hidden");
      $("workerSetupInput").value = API_BASE;
    }
  }
}

$("authForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  const code = $("passcodeInput").value.trim();
  if (!code) return;
  localStorage.setItem("quietvoice:passcode", code);
  try {
    const resp = await apiFetch("/api/auth/check");
    if (resp.ok) {
      $("authGate").classList.add("hidden");
      $("authError").classList.add("hidden");
      await Promise.all([loadDrills(), refreshMetrics()]);
    }
  } catch {
    localStorage.removeItem("quietvoice:passcode");
    $("authError").textContent = "Incorrect passcode — please try again.";
    $("authError").classList.remove("hidden");
  }
});

function setWorkerUrl(rawUrl) {
  const url = (rawUrl || "").trim().replace(/\/+$/, "");
  if (!url) return;
  API_BASE = url;
  localStorage.setItem("quietvoice:api_base", url);
  $("serverUrlInput").value = url;
  $("workerSetupInput").value = url;
  initBackend();
}

$("saveServerUrlBtn").addEventListener("click", () => setWorkerUrl($("serverUrlInput").value));
$("workerSetupForm").addEventListener("submit", (e) => {
  e.preventDefault();
  setWorkerUrl($("workerSetupInput").value);
});

async function loadDrills() {
  try {
    const r = await apiFetch("/api/drills");
    const data = await r.json();
    drills = data.drills || [];
    renderDrill();
  } catch {}
}

function renderDrill() {
  if (!drills.length) return;
  const d = drills[drillIdx % drills.length];
  $("drillCounter").textContent = `Sentence ${(drillIdx % drills.length) + 1} / ${drills.length}`;
  $("drillCategory").textContent = d.category;
  $("drillPrompt").textContent = `"${d.text}"`;
}

// --- Webcam + Dual-View [FACE | LIPS 2x] Pipeline ---
async function initCamera() {
  try {
    mediaStream = await navigator.mediaDevices.getUserMedia({
      video: { width: 640, height: 480, frameRate: { ideal: 25, max: 30 } },
      audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: true },
    });
    const video = $("webcam");
    video.srcObject = mediaStream;
    await video.play();
    requestAnimationFrame(renderCameraFrame);
  } catch (err) {
    $("statusKicker").textContent = "Camera/mic permission needed";
    $("heroSubline").textContent = `Allow camera and microphone access in Chrome to begin (${err.message}).`;
  }
}

async function renderCameraFrame() {
  const video = $("webcam");
  if (video.readyState >= 2) {
    const w = video.videoWidth || 640;
    const h = video.videoHeight || 480;

    if (faceDetector) {
      try {
        const faces = await faceDetector.detect(video);
        lastFaceBox = faces.length ? faces[0].boundingBox : null;
      } catch {
        lastFaceBox = null;
      }
    } else {
      lastFaceBox = { x: w * 0.28, y: h * 0.14, width: w * 0.44, height: h * 0.72 };
    }

    const dctx = $("dualCanvas").getContext("2d", { willReadFrequently: true });
    let mouthBox = null;
    if (lastFaceBox) {
      const f = lastFaceBox;
      mouthBox = {
        x: Math.max(0, f.x + f.width * 0.2),
        y: Math.max(0, f.y + f.height * 0.62),
        width: Math.min(w, f.width * 0.6),
        height: Math.min(h, f.height * 0.34),
      };
      dctx.drawImage(video, f.x, f.y, f.width, f.height, 0, 0, 256, 256);
      dctx.drawImage(video, mouthBox.x, mouthBox.y, mouthBox.width, mouthBox.height, 256, 0, 256, 256);
    } else {
      dctx.drawImage(video, 0, 0, w, h, 0, 0, 256, 256);
      dctx.drawImage(video, w * 0.3, h * 0.45, w * 0.4, h * 0.4, 256, 0, 256, 256);
    }

    const img = dctx.getImageData(256, 0, 256, 256).data;
    let sum = 0, sumSq = 0, cnt = 0;
    for (let i = 0; i < img.length; i += 16) {
      const lum = 0.299 * img[i] + 0.587 * img[i + 1] + 0.114 * img[i + 2];
      sum += lum;
      sumSq += lum * lum;
      cnt++;
    }
    const meanLum = sum / Math.max(cnt, 1);
    const stdLum = Math.sqrt(Math.max(0, sumSq / Math.max(cnt, 1) - meanLum * meanLum));
    latestBrightness = meanLum;
    latestLipVisible = Boolean(lastFaceBox) && meanLum >= 28 && stdLum >= 6;
    latestFailureReason = !lastFaceBox
      ? "Can't see your face or lips"
      : meanLum < 28
        ? "Too dark to read your lips"
        : "Your mouth looks covered";

    dctx.fillStyle = "#FAF9F5";
    dctx.font = "600 13px sans-serif";
    dctx.fillText("FACE", 10, 18);
    dctx.fillText("LIPS 2x", 266, 18);

    // Draw into optional preview canvas only if user expanded the drawer
    if (!$("camDrawer").classList.contains("hidden")) {
      const pctx = $("previewCanvas").getContext("2d");
      pctx.drawImage($("dualCanvas"), 0, 0, 480, 240);
      $("lipBanner").classList.toggle("hidden", latestLipVisible);
      $("lipBanner").textContent = latestFailureReason;
    }

    if (isRecording) {
      frameStats.total += 1;
      if (latestLipVisible) frameStats.visible += 1;
      frameStats.brightnessSum += meanLum;
    }

    const tierLabel = latestLipVisible
      ? (meanLum >= CLEAN_MIN_BRIGHT ? "Clean" : "Dim")
      : "Hidden";
    $("camStats").textContent = `Light ${Math.round(meanLum)} · ${tierLabel}`;
    updateHeroCopy();
  }
  requestAnimationFrame(renderCameraFrame);
}

// --- Recording (with 0.4s Closing Tail) ---
function startRecording(mode, expectedPrompt = "") {
  if (!mediaStream) return;
  if (!latestLipVisible && mode !== "voiced_shadow") {
    updateHeroCopy();
    return;
  }

  currentCaptureMode = mode;
  activeExpectedPrompt = expectedPrompt;
  frameStats = { total: 0, visible: 0, brightnessSum: 0 };
  videoChunks = [];
  audioChunks = [];
  recordStartTs = performance.now();
  isRecording = true;

  const canvasStream = $("dualCanvas").captureStream(25);
  const mime = MediaRecorder.isTypeSupported("video/webm;codecs=vp8") ? "video/webm;codecs=vp8" : "video/webm";
  videoRecorder = new MediaRecorder(canvasStream, { mimeType: mime });
  videoRecorder.ondataavailable = (e) => { if (e.data.size > 0) videoChunks.push(e.data); };
  videoRecorder.start(200);

  if (mode === "voiced_shadow") {
    const audioOnly = new MediaStream(mediaStream.getAudioTracks());
    audioRecorder = new MediaRecorder(audioOnly, { mimeType: "audio/webm" });
    audioRecorder.ondataavailable = (e) => { if (e.data.size > 0) audioChunks.push(e.data); };
    audioRecorder.start(200);
  } else {
    audioRecorder = null;
  }

  $("speakBtn").classList.add("recording");
  $("speakBtn").textContent = "Stop";
  $("drillRunBtn").classList.add("recording");
  $("drillRunBtn").textContent = "Stop & score";
  $("copyState").textContent = "";

  if (mode === "silent_checkin") {
    let pct = 0;
    $("drillBar").style.width = "0%";
    clearInterval(drillTimer);
    drillTimer = setInterval(() => {
      pct = Math.min(100, pct + 3);
      $("drillBar").style.width = `${pct}%`;
    }, 150);
  }
  updateHeroCopy();
}

function stopRecording() {
  if (!isRecording) return;
  clearInterval(drillTimer);
  $("speakBtn").textContent = "Finishing…";

  setTimeout(async () => {
    isRecording = false;
    $("speakBtn").classList.remove("recording");
    $("speakBtn").textContent = "Start speaking";
    $("drillRunBtn").classList.remove("recording");
    $("drillRunBtn").textContent = "Mouth silently";

    const durationS = (performance.now() - recordStartTs) / 1000.0;
    const visRatio = frameStats.total ? frameStats.visible / frameStats.total : 0;
    const avgBright = frameStats.total ? frameStats.brightnessSum / frameStats.total : latestBrightness;

    const waitStop = (rec) =>
      new Promise((resolve) => {
        if (!rec || rec.state === "inactive") return resolve();
        rec.onstop = () => resolve();
        rec.stop();
      });

    await Promise.all([waitStop(videoRecorder), waitStop(audioRecorder)]);
    updateHeroCopy();
    await uploadClip(durationS, visRatio, avgBright);
  }, POST_RELEASE_TAIL_MS);
}

async function uploadClip(durationS, visRatio, avgBright) {
  const form = new FormData();
  form.append("mode", currentCaptureMode);
  form.append("visible_ratio", visRatio.toFixed(3));
  form.append("avg_brightness", avgBright.toFixed(1));
  form.append("duration_s", durationS.toFixed(2));
  form.append("expected_prompt", activeExpectedPrompt);
  form.append("language", $("languageSelect").value || "en");
  form.append("video", new Blob(videoChunks, { type: "video/webm" }), "dual_view.webm");
  if (audioChunks.length) {
    form.append("audio", new Blob(audioChunks, { type: "audio/webm" }), "voice.webm");
  }

  $("copyState").textContent = currentCaptureMode === "voiced_shadow" ? "Transcribing…" : "Reading lips…";
  try {
    const resp = await apiFetch("/api/utterance", { method: "POST", body: form });
    const data = await resp.json();
    lastUtteranceId = data.utterance_id;
    lastSavedText = data.text || "";

    if (currentCaptureMode === "silent_checkin") {
      const acc = data.eval?.word_accuracy != null ? `${Math.round(data.eval.word_accuracy * 100)}%` : "—";
      $("drillFeedback").classList.remove("hidden");
      $("drillFeedback").textContent = `Lips read: "${data.text || "unreadable"}" · True-silent match: ${acc}`;
      $("copyState").textContent = "";
      refreshMetrics();
      return;
    }

    if (!data.readable || !data.text) {
      $("copyState").textContent = "Couldn't read clearly";
      return;
    }

    $("transcriptInput").value = data.text;
    $("saveFixBtn").classList.add("hidden");
    await navigator.clipboard.writeText(data.text).catch(() => {});
    $("copyState").textContent = "Copied";

    if (currentCaptureMode === "voiced_shadow") {
      const tier = visRatio >= CLEAN_MIN_VIS && avgBright >= CLEAN_MIN_BRIGHT ? "clean" : "dim";
      $("shadowNote").classList.remove("hidden");
      $("shadowNoteText").textContent = "Lip-only model is scoring this clip quietly in the background.";
      $("shadowAccTag").textContent = `${data.split} · ${tier}`;
    } else {
      $("shadowNote").classList.add("hidden");
    }
    syncPipUI(data.text);
    setTimeout(refreshMetrics, 2500);
  } catch (err) {
    $("copyState").textContent = err.message;
  }
}

// --- Inline Typo Correction & Insert ---
$("transcriptInput").addEventListener("input", () => {
  const cur = $("transcriptInput").value.trim();
  const changed = Boolean(lastUtteranceId && cur && cur !== lastSavedText);
  $("saveFixBtn").classList.toggle("hidden", !changed);
});

async function saveCorrectionIfNeeded() {
  const cur = $("transcriptInput").value.trim();
  if (!lastUtteranceId || !cur || cur === lastSavedText) return;
  await apiFetch(`/api/utterance/${lastUtteranceId}/correct`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ corrected_text: cur }),
  });
  lastSavedText = cur;
  $("saveFixBtn").classList.add("hidden");
  $("copyState").textContent = "Correction saved & copied";
  await navigator.clipboard.writeText(cur).catch(() => {});
  refreshMetrics();
}

$("saveFixBtn").addEventListener("click", saveCorrectionIfNeeded);
$("copyBtn").addEventListener("click", async () => {
  await saveCorrectionIfNeeded();
  const text = $("transcriptInput").value.trim();
  if (!text) return;
  await navigator.clipboard.writeText(text).catch(() => {});
  $("copyState").textContent = "Copied";
});

async function insertIntoActiveChat() {
  await saveCorrectionIfNeeded();
  const text = $("transcriptInput").value.trim();
  if (!text) return;
  await navigator.clipboard.writeText(text).catch(() => {});
  if (IS_EXTENSION) {
    chrome.runtime.sendMessage({ type: "INSERT_TEXT_ACTIVE_TAB", text }, (resp) => {
      $("copyState").textContent = resp?.ok ? "Inserted" : "Copied";
    });
  } else {
    $("copyState").textContent = "Copied";
  }
}
$("insertBtn").addEventListener("click", insertIntoActiveChat);

// --- Metrics & Plain-English Story ---
async function refreshMetrics() {
  try {
    const r = await apiFetch("/api/metrics");
    const m = await r.json();
    const fmt = (v) => (v == null ? "—" : `${Math.round(v)}%`);

    const cleanToday = m.model_vs_input?.clean_input_today?.word_accuracy_pct;
    const degToday = m.model_vs_input?.degraded_input_today?.word_accuracy_pct;
    const silentVal = m.true_silent?.word_accuracy_pct;
    const voicedVal = m.voiced_lip_only?.word_accuracy_pct;
    const displayClean = cleanToday ?? voicedVal;

    $("statClean").textContent = fmt(displayClean);
    $("statSilent").textContent = fmt(silentVal);
    $("statClips").textContent = String(m.total_utterances ?? 0);

    $("progClean").textContent = fmt(displayClean);
    $("progCleanBar").style.width = `${displayClean || 0}%`;
    $("progDeg").textContent = fmt(degToday);
    $("progDegBar").style.width = `${degToday || 0}%`;
    $("progSilent").textContent = fmt(silentVal);
    $("progSilentBar").style.width = `${silentVal || 0}%`;

    const ch = m.capture_health_today || m.capture_health || {};
    $("progCleanRate").textContent = `Clean capture rate: ${Math.round(ch.clean_rate_pct || 0)}%`;
    $("progSttRate").textContent = `Voice STT edits: ${Math.round(ch.stt_edit_rate_pct || 0)}%`;

    if (displayClean != null && degToday != null) {
      $("storyHeadline").textContent = `Your model reads ${Math.round(displayClean)}% cleanly in good light, versus ${Math.round(degToday)}% in dim light.`;
    } else if (displayClean != null) {
      $("storyHeadline").textContent = `Your lip model is reading at ${Math.round(displayClean)}% on clean clips today.`;
    }

    const hits = new Set((m.milestones_sent || []).map((x) => x.threshold_pct));
    document.querySelectorAll(".ms-chip").forEach((el) => {
      const thr = Number(el.dataset.thr);
      el.classList.toggle("hit", hits.has(thr));
      el.textContent = hits.has(thr) ? `✓ ${thr}%` : `${thr}%`;
    });

    const confEl = $("confusionPills");
    if (m.top_confusions?.length) {
      confEl.innerHTML = m.top_confusions
        .map((c) => `<span class="soft-tag">${c.predicted_word} → <b>${c.truth_word}</b> (${c.count}×)</span>`)
        .join("");
    }
  } catch {}
}

// --- Document Picture-in-Picture Mini-Window (Still Rhythm pattern!) ---
function syncPipUI(latestText) {
  if (!pipWindow || pipWindow.closed) return;
  const doc = pipWindow.document;
  const statusEl = doc.getElementById("pipStatus");
  const btnEl = doc.getElementById("pipSpeakBtn");
  if (statusEl) {
    statusEl.textContent = latestText
      ? `Copied: "${latestText}"`
      : isRecording
        ? "Listening… tap Stop when done"
        : latestLipVisible
          ? "Lips visible · ready"
          : latestFailureReason;
  }
  if (btnEl) btnEl.textContent = isRecording ? "Stop" : "Speak";
}

$("pipBtn").addEventListener("click", async () => {
  if (pipWindow && !pipWindow.closed) {
    pipWindow.close();
    pipWindow = null;
    return;
  }
  if (!("documentPictureInPicture" in window)) {
    $("copyState").textContent = "Mini-window requires Chrome desktop";
    return;
  }
  try {
    pipWindow = await window.documentPictureInPicture.requestWindow({ width: 320, height: 148 });
    const theme = document.documentElement.getAttribute("data-theme") || "light";
    const bg = theme === "dark" ? "#1A1917" : "#FAF9F5";
    const ink = theme === "dark" ? "#F2EFE8" : "#1F1E1C";
    const muted = theme === "dark" ? "#B2ACA1" : "#5C5952";
    const accent = theme === "dark" ? "#D97757" : "#C96442";
    pipWindow.document.body.style.cssText = `margin:0;padding:16px;background:${bg};color:${ink};font-family:-apple-system,BlinkMacSystemFont,sans-serif;`;
    pipWindow.document.body.innerHTML = `
      <div style="font-size:12px;font-weight:600;margin-bottom:6px;">Quiet Voice</div>
      <div id="pipStatus" style="font-size:12px;color:${muted};margin-bottom:12px;line-height:1.4;">Lips visible · ready</div>
      <div style="display:flex;gap:8px;">
        <button id="pipSpeakBtn" style="flex:1;border:none;border-radius:999px;padding:8px 14px;background:${accent};color:#fff;font-weight:600;cursor:pointer;">Speak</button>
        <button id="pipCopyBtn" style="border:1px solid rgba(128,128,128,0.25);border-radius:999px;padding:8px 12px;background:transparent;color:${ink};cursor:pointer;">Copy</button>
      </div>
    `;
    pipWindow.document.getElementById("pipSpeakBtn").addEventListener("click", () => {
      if (isRecording) stopRecording();
      else startRecording(activeMode);
    });
    pipWindow.document.getElementById("pipCopyBtn").addEventListener("click", () => {
      const t = $("transcriptInput").value.trim();
      if (t) navigator.clipboard.writeText(t).catch(() => {});
    });
    syncPipUI();
  } catch (err) {
    $("copyState").textContent = `Mini-window unavailable: ${err.message}`;
  }
});

// --- Wire Buttons & Shortcuts ---
$("speakBtn").addEventListener("click", () => {
  if (isRecording) stopRecording();
  else startRecording(activeMode);
});
$("toggleDrillBtn").addEventListener("click", () => $("drillDrawer").classList.toggle("hidden"));
$("toggleCamBtn").addEventListener("click", () => $("camDrawer").classList.toggle("hidden"));
$("drillRunBtn").addEventListener("click", () => {
  if (isRecording) stopRecording();
  else startRecording("silent_checkin", drills[drillIdx % drills.length]?.text || "");
});
$("drillNextBtn").addEventListener("click", () => {
  drillIdx += 1;
  $("drillBar").style.width = "0%";
  $("drillFeedback").classList.add("hidden");
  renderDrill();
});
$("refreshMetricsBtn").addEventListener("click", refreshMetrics);
$("sendReportBtn").addEventListener("click", async () => {
  $("reportStatus").classList.remove("hidden");
  $("reportStatus").textContent = "Sending report…";
  try {
    const r = await apiFetch("/api/report/send", { method: "POST" });
    const data = await r.json();
    $("reportStatus").textContent = data.delivered
      ? `Report dispatched (${data.to}).`
      : data.path
        ? `Saved locally (${data.path}) — configure Gmail secrets to email.`
        : `Not dispatched (${data.to || "add GITHUB_DISPATCH_TOKEN secret on Worker"}).`;
  } catch (err) {
    $("reportStatus").textContent = `Could not send: ${err.message}`;
  }
});

window.addEventListener("keydown", (e) => {
  if (e.altKey && e.shiftKey && e.code === "KeyS") {
    e.preventDefault();
    if (isRecording) stopRecording();
    else startRecording(activeMode);
  } else if (e.altKey && e.shiftKey && e.code === "KeyV") {
    e.preventDefault();
    insertIntoActiveChat();
  }
});

if (IS_EXTENSION && chrome.runtime?.onMessage) {
  chrome.runtime.onMessage.addListener((msg) => {
    if (msg?.type === "HOTKEY_COMMAND") {
      if (msg.command === "toggle-record") {
        if (isRecording) stopRecording();
        else startRecording(activeMode);
      } else if (msg.command === "insert-last") {
        insertIntoActiveChat();
      }
    }
  });
}

initBackend();
initCamera();
