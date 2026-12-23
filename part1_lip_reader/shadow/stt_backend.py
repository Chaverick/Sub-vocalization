"""Pluggable Voice Speech-to-Text (STT) backends for Shadow-Mode ground-truth capture.

Optimized for Indian-origin English (+ future Hindi/Hinglish code-switching) and
16 GB Apple Silicon M4 laptops:
  - `mlx-whisper` (local Apple M4 GPU, <0.5s latency, zero cloud cost, ~1 GB RAM)
  - `gemini` (Google GenAI audio transcription, zero local RAM)
  - `openai` (OpenAI audio transcription API)
  - `mock` (offline deterministic testing)
"""

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Optional


class VoiceSTTBackend(ABC):
    name: str = "base_stt"

    @abstractmethod
    def transcribe_audio(self, audio_path: Path, language: str = "en") -> str:
        """Transcribe a voice audio file (WAV/WebM/MP3) into clean ground-truth text."""


class MLXWhisperSTTBackend(VoiceSTTBackend):
    """Local Apple Silicon M4 STT using mlx-whisper (Whisper Large-v3-Turbo)."""

    def __init__(self, model_repo: str = "mlx-community/whisper-large-v3-turbo") -> None:
        self.model_repo = model_repo
        self.name = f"mlx_whisper:{model_repo}"

    def transcribe_audio(self, audio_path: Path, language: str = "en") -> str:
        try:
            import mlx_whisper  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "Install mlx-whisper on Apple Silicon: pip install mlx-whisper"
            ) from exc

        kwargs = {"path_or_hf_repo": self.model_repo}
        if language and language != "auto":
            kwargs["language"] = language
        result = mlx_whisper.transcribe(str(audio_path), **kwargs)
        return str(result.get("text", "") or "").strip()


class GeminiAudioSTTBackend(VoiceSTTBackend):
    """Cloud STT via Google Gemini (handles Indian English & Hinglish accurately, 0 local RAM)."""

    def __init__(
        self,
        model: str = "gemini-3-flash-preview",
        api_key: Optional[str] = None,
    ) -> None:
        self.model = model
        self.api_key = api_key or os.getenv("GEMINI_API_KEY")
        self.name = f"gemini_stt:{model}"
        if not self.api_key:
            raise ValueError("GEMINI_API_KEY is not set.")
        from google import genai  # type: ignore

        self._client = genai.Client(api_key=self.api_key)

    def transcribe_audio(self, audio_path: Path, language: str = "en") -> str:
        from google.genai import types  # type: ignore

        suffix = audio_path.suffix.lower()
        mime_map = {
            ".wav": "audio/wav",
            ".webm": "audio/webm",
            ".mp3": "audio/mp3",
            ".m4a": "audio/mp4",
            ".ogg": "audio/ogg",
        }
        mime_type = mime_map.get(suffix, "audio/webm")
        lang_note = (
            "English (speaker may have an Indian English accent or technical terms)"
            if language == "en"
            else f"language hint: {language}"
        )
        prompt = (
            f"Transcribe the spoken audio verbatim into clean punctuated text ({lang_note}). "
            "Output ONLY the transcript with no extra commentary."
        )
        resp = self._client.models.generate_content(
            model=self.model,
            contents=types.Content(
                parts=[
                    types.Part(inline_data=types.Blob(data=audio_path.read_bytes(), mime_type=mime_type)),
                    types.Part(text=prompt),
                ]
            ),
            config=types.GenerateContentConfig(temperature=0.0),
        )
        return (getattr(resp, "text", "") or "").strip()


class OpenAIAudioSTTBackend(VoiceSTTBackend):
    """Cloud STT via OpenAI Audio Transcriptions API."""

    def __init__(
        self,
        model: str = "gpt-4o-mini-transcribe",
        api_key: Optional[str] = None,
    ) -> None:
        self.model = model
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        self.name = f"openai_stt:{model}"
        if not self.api_key:
            raise ValueError("OPENAI_API_KEY is not set.")
        from openai import OpenAI  # type: ignore

        self._client = OpenAI(api_key=self.api_key)

    def transcribe_audio(self, audio_path: Path, language: str = "en") -> str:
        with audio_path.open("rb") as fh:
            kwargs = {"model": self.model, "file": fh}
            if language and language != "auto":
                kwargs["language"] = language
            resp = self._client.audio.transcriptions.create(**kwargs)
        return str(getattr(resp, "text", "") or "").strip()


class MockVoiceSTTBackend(VoiceSTTBackend):
    name = "mock_stt"

    def __init__(self, canned_text: str = "check the git diff and run unit tests") -> None:
        self.canned_text = canned_text

    def transcribe_audio(self, audio_path: Path, language: str = "en") -> str:
        return self.canned_text


def create_stt_backend(name: Optional[str] = None) -> VoiceSTTBackend:
    choice = (name or os.getenv("LIPREAD_STT_BACKEND", "gemini")).strip().lower()
    if choice in {"mlx", "mlx-whisper", "mlx_whisper"}:
        return MLXWhisperSTTBackend(
            model_repo=os.getenv("LIPREAD_MLX_WHISPER_MODEL", "mlx-community/whisper-large-v3-turbo")
        )
    if choice == "gemini":
        return GeminiAudioSTTBackend(
            model=os.getenv("LIPREAD_GEMINI_MODEL", "gemini-3-flash-preview")
        )
    if choice == "openai":
        return OpenAIAudioSTTBackend(
            model=os.getenv("LIPREAD_OPENAI_STT_MODEL", "gpt-4o-mini-transcribe")
        )
    if choice == "mock":
        return MockVoiceSTTBackend()
    raise ValueError(f"Unknown STT backend '{choice}'. Choose: mlx, gemini, openai, mock.")
