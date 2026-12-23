"""Configuration for Part 1 Camera Lip Reader."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv


def _env_bool(key: str, default: bool) -> bool:
    raw = os.getenv(key)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass
class AppConfig:
    """Runtime settings for the lip-reading hotkey assistant."""

    backend: str = "gemini"
    gemini_model: str = "gemini-3-flash-preview"
    openai_model: str = "gpt-6.3-astra"
    flare_cmd: str = ""
    rescorer_backend: str = ""  # Optional: "gemini" or "openai" to rescore FLARE output

    camera_index: int = 0
    capture_fps: int = 25
    api_fps: int = 15
    max_record_seconds: float = 20.0

    # Lip visibility guard thresholds ("when you can't see my lips, you can't read")
    min_visible_ratio: float = 0.40
    min_mouth_brightness: float = 28.0
    max_head_yaw: float = 0.45
    min_lip_motion_std: float = 0.008

    # Hotkeys & clipboard behavior
    record_hotkey: str = "<ctrl>+<shift>+<space>"
    paste_hotkey: str = "<ctrl>+<shift>+v"
    auto_paste: bool = False
    preview: bool = False
    allow_unseen_start: bool = False

    # Optional context hint (kept mild to avoid hallucination)
    context_hint: str = ""

    # Local session logging (feeds personal fine-tuning & Part 2 RF sync)
    save_dataset: bool = False
    dataset_dir: Path = field(default_factory=lambda: Path("data/sessions"))

    @classmethod
    def from_env(cls) -> "AppConfig":
        """Load configuration defaults from environment / .env file."""
        load_dotenv()
        return cls(
            backend=os.getenv("LIPREAD_BACKEND", "gemini").strip().lower(),
            gemini_model=os.getenv("LIPREAD_GEMINI_MODEL", "gemini-3-flash-preview").strip(),
            openai_model=os.getenv("LIPREAD_OPENAI_MODEL", "gpt-6.3-astra").strip(),
            flare_cmd=os.getenv("LIPREAD_FLARE_CMD", "").strip(),
            rescorer_backend=os.getenv("LIPREAD_RESCORER_BACKEND", "").strip().lower(),
            camera_index=int(os.getenv("LIPREAD_CAMERA_INDEX", "0")),
            capture_fps=int(os.getenv("LIPREAD_CAPTURE_FPS", "25")),
            api_fps=int(os.getenv("LIPREAD_TARGET_FPS", "15")),
            record_hotkey=os.getenv("LIPREAD_RECORD_HOTKEY", "<ctrl>+<shift>+<space>"),
            paste_hotkey=os.getenv("LIPREAD_PASTE_HOTKEY", "<ctrl>+<shift>+v"),
            auto_paste=_env_bool("LIPREAD_AUTO_PASTE", False),
            save_dataset=_env_bool("LIPREAD_SAVE_DATASET", False),
            context_hint=os.getenv("LIPREAD_CONTEXT_HINT", "").strip(),
        )
