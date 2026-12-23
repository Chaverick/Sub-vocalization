"""Base interfaces and shared prompts for Part 1 lip-reading backends."""

from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Optional

from ..recorder import RecordingResult


@dataclass
class LipReadResult:
    """Structured output returned by any lip-reading backend."""

    readable: bool
    text: str
    backend: str
    confidence: float = 0.0
    alternatives: List[str] = field(default_factory=list)
    reason: str = "ok"
    latency_s: float = 0.0
    raw_response: str = ""


def build_lip_reading_prompt(context_hint: str = "", vsr_candidates: Optional[List[str]] = None) -> str:
    """Prompt engineered for high-FPS silent lip reading with strict anti-hallucination rules."""
    parts = [
        "You are an expert visual speech recognition (lip-reading) assistant.",
        "You are viewing a SILENT video with NO audio. Each frame shows the speaker's full face on the left (FACE) and a 2x brightness-normalized close-up of their mouth on the right (LIPS 2x).",
        "",
        "CRITICAL RULES:",
        "1. First inspect whether the speaker's lips are clearly visible and actively articulating words.",
        "2. If the speaker's lips are NOT visible, obscured, too dark, out of frame, or NOT moving to form words, you MUST return readable=false and an empty text string. NEVER invent or hallucinate dialogue.",
        "3. Pay close attention to viseme transitions frame-by-frame: bilabials (p/b/m), labiodentals (f/v), dental/alveolar tongue visibility (th/l/t/d), lip rounding (o/oo/w/sh), and jaw drop (a/ah/i).",
        "4. Use English language fluency to disambiguate homophenes (e.g., pat/bat/mat) into the most natural phrase.",
    ]

    if context_hint:
        parts.append(f"5. Mild domain context (do NOT hallucinate words from this hint if lips don't match): {context_hint}")

    if vsr_candidates:
        formatted = "\n".join(f"   - {c}" for c in vsr_candidates if c.strip())
        parts.extend(
            [
                "",
                "Specialized lip-reading model hypotheses (treat as strong viseme anchors, verify against the mouth frames and fix homophene/grammar errors):",
                formatted,
            ]
        )

    parts.extend(
        [
            "",
            "Return ONLY valid JSON with this exact schema (no markdown fences, no commentary):",
            '{"readable": true, "text": "the exact words mouthed", "confidence": 0.0, "alternatives": ["alt 1", "alt 2"], "reason": "ok or why unreadable"}',
        ]
    )
    return "\n".join(parts)


def parse_json_lip_result(raw_text: str, backend_name: str, latency_s: float) -> LipReadResult:
    """Robustly parse JSON returned by an LLM/VLM lip-reading backend."""
    cleaned = raw_text.strip()
    # Strip markdown code fences if a model wrapped JSON anyway
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1)
    else:
        brace_match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if brace_match:
            cleaned = brace_match.group(0)

    try:
        payload = json.loads(cleaned)
        readable = bool(payload.get("readable", False))
        text = str(payload.get("text", "") or "").strip()
        if not text:
            readable = False
        confidence = float(payload.get("confidence", 0.0) or 0.0)
        alts = [str(a).strip() for a in payload.get("alternatives", []) if str(a).strip()]
        reason = str(payload.get("reason", "ok" if readable else "unreadable") or "ok")
        return LipReadResult(
            readable=readable,
            text=text,
            backend=backend_name,
            confidence=max(0.0, min(1.0, confidence)),
            alternatives=alts,
            reason=reason,
            latency_s=latency_s,
            raw_response=raw_text,
        )
    except Exception:
        # Fallback: treat non-empty plain text as transcript unless it signals unreadability
        lower = raw_text.lower()
        if not raw_text.strip() or "cannot see" in lower or "can't see" in lower or "unreadable" in lower:
            return LipReadResult(
                readable=False,
                text="",
                backend=backend_name,
                confidence=0.0,
                reason=raw_text.strip() or "unreadable",
                latency_s=latency_s,
                raw_response=raw_text,
            )
        return LipReadResult(
            readable=True,
            text=raw_text.strip(),
            backend=backend_name,
            confidence=0.5,
            reason="ok",
            latency_s=latency_s,
            raw_response=raw_text,
        )


class LipReaderBackend(ABC):
    """Abstract interface implemented by Gemini, OpenAI, FLARE, and Mock backends."""

    name: str = "base"

    @abstractmethod
    def transcribe(
        self,
        recording: RecordingResult,
        context_hint: str = "",
        vsr_candidates: Optional[List[str]] = None,
    ) -> LipReadResult:
        """Transcribe silently mouthed speech from a RecordingResult."""
