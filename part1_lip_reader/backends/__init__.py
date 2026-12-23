"""Backend factory for Part 1 Lip Reader."""

from __future__ import annotations

from ..config import AppConfig
from .base import LipReadResult, LipReaderBackend
from .flare_backend import LocalVSRBackend
from .gemini_backend import GeminiLipReaderBackend
from .mock_backend import MockLipReaderBackend
from .openai_backend import OpenAILipReaderBackend

__all__ = [
    "LipReadResult",
    "LipReaderBackend",
    "GeminiLipReaderBackend",
    "OpenAILipReaderBackend",
    "LocalVSRBackend",
    "MockLipReaderBackend",
    "create_backend",
]


def create_backend(config: AppConfig) -> LipReaderBackend:
    """Instantiate the configured lip-reading backend."""
    name = config.backend.strip().lower()
    if name == "gemini":
        return GeminiLipReaderBackend(
            model=config.gemini_model,
            target_fps=config.api_fps,
        )
    if name == "openai":
        return OpenAILipReaderBackend(
            model=config.openai_model,
            target_fps=config.api_fps,
        )
    if name in {"flare", "vsr", "local"}:
        rescorer = None
        if config.rescorer_backend == "gemini":
            rescorer = GeminiLipReaderBackend(
                model=config.gemini_model,
                target_fps=config.api_fps,
            )
        elif config.rescorer_backend == "openai":
            rescorer = OpenAILipReaderBackend(
                model=config.openai_model,
                target_fps=config.api_fps,
            )
        return LocalVSRBackend(
            command_template=config.flare_cmd,
            rescorer=rescorer,
        )
    if name == "mock":
        return MockLipReaderBackend()
    raise ValueError(
        f"Unknown backend '{config.backend}'. Choose one of: gemini, openai, flare, mock."
    )
