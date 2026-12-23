"""Cross-platform clipboard copy and hotkey-driven paste into the active chat box."""

from __future__ import annotations

import platform
import time
from typing import Callable, Optional


class ClipboardPasteManager:
    """Copies transcripts to the OS clipboard and triggers Cmd+V / Ctrl+V on demand."""

    def __init__(
        self,
        copy_fn: Optional[Callable[[str], None]] = None,
        paste_fn: Optional[Callable[[], None]] = None,
    ) -> None:
        self._copy_fn = copy_fn
        self._paste_fn = paste_fn
        self.last_text: str = ""

    def copy(self, text: str) -> None:
        """Store `text` as the latest transcript and place it on the system clipboard."""
        cleaned = text.strip()
        self.last_text = cleaned
        if not cleaned:
            return
        if self._copy_fn is not None:
            self._copy_fn(cleaned)
            return
        import pyperclip  # type: ignore

        pyperclip.copy(cleaned)

    def paste_last(self, delay_s: float = 0.08) -> bool:
        """Ensure the last transcript is on the clipboard and trigger OS paste.

        Returns True if text was pasted, False if there is no previous transcript yet.
        """
        if not self.last_text:
            return False

        self.copy(self.last_text)
        if delay_s > 0:
            time.sleep(delay_s)

        if self._paste_fn is not None:
            self._paste_fn()
            return True

        from pynput.keyboard import Controller, Key  # type: ignore

        kb = Controller()
        modifier = Key.cmd if platform.system() == "Darwin" else Key.ctrl
        with kb.pressed(modifier):
            kb.press("v")
            kb.release("v")
        return True
