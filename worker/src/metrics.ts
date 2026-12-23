// Pure TypeScript WER/CER & word-level homophene confusion extractor (mirrors Python shadow/metrics.ts)

import { CLEAN_MIN_BRIGHTNESS, CLEAN_MIN_VISIBILITY } from "./env";

export interface AlignmentMetrics {
  reference: string;
  hypothesis: string;
  wer: number;
  wordAccuracy: number;
  cer: number;
  charAccuracy: number;
  confusionPairs: Array<[string, string]>;
}

export function normalizeText(text: string): string {
  return (text || "")
    .toLowerCase()
    .replace(/[^\p{L}\p{N}\s']/gu, " ")
    .replace(/\s+/g, " ")
    .trim();
}

export function classifyCaptureTier(visibleRatio: number, avgBrightness: number): "clean" | "degraded" {
  return visibleRatio >= CLEAN_MIN_VISIBILITY && avgBrightness >= CLEAN_MIN_BRIGHTNESS
    ? "clean"
    : "degraded";
}

export function assignSplit(id: string, valRatio = 0.2): "train" | "val" {
  // Deterministic FNV-1a 32-bit hash for leak-free 80/20 split
  let hash = 2166136261;
  for (let i = 0; i < id.length; i++) {
    hash ^= id.charCodeAt(i);
    hash = Math.imul(hash, 16777619);
  }
  const bucket = (hash >>> 0) / 4294967296;
  return bucket < valRatio ? "val" : "train";
}

function levenshteinBacktrace(ref: string[], hyp: string[]): {
  subs: number;
  dels: number;
  ins: number;
  confusions: Array<[string, string]>;
} {
  const n = ref.length;
  const m = hyp.length;
  const dp: number[][] = Array.from({ length: n + 1 }, () => new Array<number>(m + 1).fill(0));
  const back: string[][] = Array.from({ length: n + 1 }, () => new Array<string>(m + 1).fill(""));

  for (let i = 1; i <= n; i++) {
    dp[i][0] = i;
    back[i][0] = "D";
  }
  for (let j = 1; j <= m; j++) {
    dp[0][j] = j;
    back[0][j] = "I";
  }

  for (let i = 1; i <= n; i++) {
    for (let j = 1; j <= m; j++) {
      if (ref[i - 1] === hyp[j - 1]) {
        dp[i][j] = dp[i - 1][j - 1];
        back[i][j] = "M";
      } else {
        const sub = dp[i - 1][j - 1] + 1;
        const del = dp[i - 1][j] + 1;
        const ins = dp[i][j - 1] + 1;
        const best = Math.min(sub, del, ins);
        dp[i][j] = best;
        back[i][j] = best === sub ? "S" : best === del ? "D" : "I";
      }
    }
  }

  let subs = 0;
  let dels = 0;
  let ins = 0;
  const confusions: Array<[string, string]> = [];
  let i = n;
  let j = m;
  while (i > 0 || j > 0) {
    const op = back[i][j];
    if (op === "M") {
      i--;
      j--;
    } else if (op === "S") {
      subs++;
      confusions.push([hyp[j - 1], ref[i - 1]]);
      i--;
      j--;
    } else if (op === "D") {
      dels++;
      i--;
    } else {
      ins++;
      j--;
    }
  }
  confusions.reverse();
  return { subs, dels, ins, confusions };
}

export function computeAlignmentMetrics(reference: string, hypothesis: string): AlignmentMetrics {
  const refNorm = normalizeText(reference);
  const hypNorm = normalizeText(hypothesis);
  const refWords = refNorm ? refNorm.split(" ") : [];
  const hypWords = hypNorm ? hypNorm.split(" ") : [];

  let wer = 0;
  let confusionPairs: Array<[string, string]> = [];
  if (refWords.length === 0) {
    wer = hypWords.length === 0 ? 0 : 1;
  } else {
    const res = levenshteinBacktrace(refWords, hypWords);
    wer = (res.subs + res.dels + res.ins) / refWords.length;
    confusionPairs = res.confusions;
  }

  const refChars = [...refNorm];
  const hypChars = [...hypNorm];
  let cer = 0;
  if (refChars.length === 0) {
    cer = hypChars.length === 0 ? 0 : 1;
  } else {
    const c = levenshteinBacktrace(refChars, hypChars);
    cer = (c.subs + c.dels + c.ins) / refChars.length;
  }

  return {
    reference: refNorm,
    hypothesis: hypNorm,
    wer: Number(wer.toFixed(4)),
    wordAccuracy: Number(Math.max(0, 1 - wer).toFixed(4)),
    cer: Number(cer.toFixed(4)),
    charAccuracy: Number(Math.max(0, 1 - cer).toFixed(4)),
    confusionPairs,
  };
}
