// Direct Gemini REST API client for Cloudflare Workers (no Node SDK required).
// Supports:
//   1. Voice STT ground-truth transcription (Indian-English + optional Hindi/Hinglish)
//   2. High-FPS (15 FPS) Dual-View [FACE | LIPS 2x] silent lip-reading via videoMetadata.fps

export interface LipReadOutput {
  readable: boolean;
  text: string;
  confidence: number;
  reason: string;
}

function bytesToBase64(bytes: Uint8Array): string {
  let binary = "";
  const chunkSize = 0x8000;
  for (let i = 0; i < bytes.length; i += chunkSize) {
    binary += String.fromCharCode(...bytes.subarray(i, i + chunkSize));
  }
  return btoa(binary);
}

export async function transcribeAudioWithGemini(
  apiKey: string,
  model: string,
  audioBytes: Uint8Array,
  mimeType: string,
  language = "en"
): Promise<string> {
  const langNote =
    language === "en"
      ? "English (speaker may have an Indian English accent or technical coding terms)"
      : "English and/or Hindi (Hinglish code-switching allowed)";

  const url = `https://generativelanguage.googleapis.com/v1beta/models/${encodeURIComponent(model)}:generateContent?key=${encodeURIComponent(apiKey)}`;
  const body = {
    contents: [
      {
        parts: [
          {
            inline_data: {
              mime_type: mimeType || "audio/webm",
              data: bytesToBase64(audioBytes),
            },
          },
          {
            text: `Transcribe this spoken audio verbatim into clean punctuated text (${langNote}). Output ONLY the transcript with no extra commentary.`,
          },
        ],
      },
    ],
    generationConfig: { temperature: 0.0 },
  };

  const resp = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!resp.ok) {
    const errText = await resp.text();
    throw new Error(`Gemini STT failed (${resp.status}): ${errText.slice(0, 200)}`);
  }
  const json = (await resp.json()) as {
    candidates?: Array<{ content?: { parts?: Array<{ text?: string }> } }>;
  };
  return (json.candidates?.[0]?.content?.parts?.[0]?.text || "").trim();
}

export async function lipReadVideoWithGemini(
  apiKey: string,
  model: string,
  videoBytes: Uint8Array,
  mimeType: string,
  targetFps: number,
  confusionHint = ""
): Promise<LipReadOutput> {
  const promptLines = [
    "You are an expert visual speech recognition (lip-reading) assistant.",
    "You are viewing a SILENT video with NO audio. Each frame shows the speaker's full face on the left (FACE) and a 2x zoomed close-up of their mouth on the right (LIPS 2x).",
    "",
    "RULES:",
    "1. If the speaker's lips are NOT visible, obscured, too dark, or NOT moving to form words, return readable=false and empty text. NEVER hallucinate dialogue.",
    "2. Inspect viseme transitions frame-by-frame: p/b/m closures, f/v labiodentals, th/l/t/d tongue cues, o/oo/w/sh rounding, and jaw drop.",
    "3. Use English fluency to disambiguate homophenes into natural phrases.",
  ];
  if (confusionHint) {
    promptLines.push(`4. ${confusionHint}`);
  }
  promptLines.push(
    "",
    'Return ONLY valid JSON: {"readable": true, "text": "...", "confidence": 0.0, "reason": "ok"}'
  );

  const url = `https://generativelanguage.googleapis.com/v1beta/models/${encodeURIComponent(model)}:generateContent?key=${encodeURIComponent(apiKey)}`;
  const body = {
    contents: [
      {
        parts: [
          {
            inline_data: {
              mime_type: mimeType || "video/webm",
              data: bytesToBase64(videoBytes),
            },
            video_metadata: {
              fps: Math.max(1, Math.min(30, Math.round(targetFps))),
            },
          },
          { text: promptLines.join("\n") },
        ],
      },
    ],
    generationConfig: {
      temperature: 0.1,
      responseMimeType: "application/json",
    },
  };

  const resp = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!resp.ok) {
    const errText = await resp.text();
    return {
      readable: false,
      text: "",
      confidence: 0,
      reason: `gemini_error_${resp.status}: ${errText.slice(0, 120)}`,
    };
  }
  const json = (await resp.json()) as {
    candidates?: Array<{ content?: { parts?: Array<{ text?: string }> } }>;
  };
  const raw = (json.candidates?.[0]?.content?.parts?.[0]?.text || "").trim();
  try {
    const cleaned = raw.replace(/^```(?:json)?\s*/i, "").replace(/\s*```$/, "");
    const parsed = JSON.parse(cleaned) as Partial<LipReadOutput>;
    const text = String(parsed.text || "").trim();
    return {
      readable: Boolean(parsed.readable) && Boolean(text),
      text,
      confidence: Number(parsed.confidence || 0),
      reason: String(parsed.reason || (text ? "ok" : "unreadable")),
    };
  } catch {
    return {
      readable: Boolean(raw),
      text: raw,
      confidence: raw ? 0.5 : 0,
      reason: raw ? "ok" : "empty_response",
    };
  }
}
