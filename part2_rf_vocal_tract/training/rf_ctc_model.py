"""RF S21 spectrogram feature extractor + alignment-free CTC phoneme decoder.

Feature design follows Wagner & Birkholz (Scientific Reports, 2022):
  - Log-magnitude |S21(f, t)| and unwrapped phase angle(S21(f, t)) over 1.0 - 2.5 GHz
  - First-order temporal deltas (delta-mag, delta-phase) which are far more robust to
    static antenna placement shifts across sessions!
  - Per-session per-frequency z-score normalization.

Model design follows modern alignment-free biosignal-to-phoneme CTC architectures
(Gowda et al. 2025/2026, Gaddy/MONA LISA):
  - Lightweight 2D Conv stem over (channels x time x freq) -> BiGRU encoder -> CTC phoneme logits
  - Phoneme beams can then be passed into Part 1's Gemini/OpenAI LLM rescorer!
"""

from __future__ import annotations

from typing import List, Sequence

import numpy as np

from ..capture.vna_stream import RFTransmissionSweep

# Standard 39 ARPAbet English phonemes + blank (index 0) for CTC loss
CTC_BLANK = "<blank>"
ARPABET_PHONEMES: List[str] = [
    CTC_BLANK,
    "AA", "AE", "AH", "AO", "AW", "AY",
    "B", "CH", "D", "DH", "EH", "ER", "EY",
    "F", "G", "HH", "IH", "IY", "JH", "K",
    "L", "M", "N", "NG", "OW", "OY", "P",
    "R", "S", "SH", "T", "TH", "UH", "UW",
    "V", "W", "Y", "Z", "ZH",
]
PHONEME_TO_ID = {p: i for i, p in enumerate(ARPABET_PHONEMES)}


def extract_rf_features(
    sweeps: Sequence[RFTransmissionSweep],
    normalize_session: bool = True,
) -> np.ndarray:
    """Convert a sequence of complex S21 sweeps into a feature tensor.

    Input sweeps: T frames, each with s21_complex of shape (n_rx, n_freqs).
    Output shape: (T, 4 * n_rx, n_freqs) float32 where the 4 feature planes per RX
    channel are [log_mag, unwrapped_phase, delta_log_mag, delta_phase].
    """
    if not sweeps:
        raise ValueError("Need at least one RFTransmissionSweep to extract features.")

    # Stack to (T, n_rx, n_freqs)
    s21 = np.stack([sw.s21_complex for sw in sweeps], axis=0)
    log_mag = np.log(np.abs(s21) + 1e-6).astype(np.float32)
    phase = np.unwrap(np.angle(s21), axis=-1).astype(np.float32)

    # First-order temporal deltas emphasize articulator movement over static antenna drift
    delta_mag = np.diff(log_mag, axis=0, prepend=log_mag[:1])
    delta_phase = np.diff(phase, axis=0, prepend=phase[:1])

    feats = np.concatenate([log_mag, phase, delta_mag, delta_phase], axis=1)  # (T, 4*n_rx, F)

    if normalize_session and feats.shape[0] > 1:
        mean = feats.mean(axis=0, keepdims=True)
        std = feats.std(axis=0, keepdims=True) + 1e-5
        feats = (feats - mean) / std

    return feats.astype(np.float32)


def greedy_ctc_decode(logits_t_vocab: np.ndarray) -> List[str]:
    """Collapse frame-level CTC argmax indices into a phoneme sequence."""
    ids = np.argmax(logits_t_vocab, axis=-1).tolist()
    decoded: List[str] = []
    prev = -1
    for idx in ids:
        if idx != 0 and idx != prev and idx < len(ARPABET_PHONEMES):
            decoded.append(ARPABET_PHONEMES[idx])
        prev = idx
    return decoded


try:
    import torch
    import torch.nn as nn

    class RFPhonemeCTCNet(nn.Module):
        """Conv2D + BiGRU alignment-free CTC decoder for vocal-tract RF spectrograms.

        Input:  (batch, time, feat_channels, n_freqs)
        Output: (batch, time, num_phonemes) log-probabilities ready for nn.CTCLoss
        """

        def __init__(
            self,
            in_channels: int = 8,  # 4 feature planes * 2 RX antennas
            n_freqs: int = 64,
            hidden_dim: int = 256,
            num_layers: int = 3,
            num_classes: int = len(ARPABET_PHONEMES),
            dropout: float = 0.2,
        ) -> None:
            super().__init__()
            self.conv = nn.Sequential(
                nn.Conv2d(in_channels, 32, kernel_size=(3, 5), padding=(1, 2)),
                nn.BatchNorm2d(32),
                nn.GELU(),
                nn.MaxPool2d(kernel_size=(1, 2)),
                nn.Conv2d(32, 64, kernel_size=(3, 5), padding=(1, 2)),
                nn.BatchNorm2d(64),
                nn.GELU(),
                nn.MaxPool2d(kernel_size=(1, 2)),
            )
            freq_after_pool = max(1, n_freqs // 4)
            self.proj = nn.Linear(64 * freq_after_pool, hidden_dim)
            self.rnn = nn.GRU(
                input_size=hidden_dim,
                hidden_size=hidden_dim,
                num_layers=num_layers,
                batch_first=True,
                bidirectional=True,
                dropout=dropout if num_layers > 1 else 0.0,
            )
            self.head = nn.Linear(hidden_dim * 2, num_classes)

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            # x: (B, T, C, F) -> Conv2d expects (B, C, T, F)
            h = self.conv(x.permute(0, 2, 1, 3))
            b, c, t, f = h.shape
            h = h.permute(0, 2, 1, 3).reshape(b, t, c * f)
            h = self.proj(h)
            h, _ = self.rnn(h)
            return torch.log_softmax(self.head(h), dim=-1)

except ImportError:
    RFPhonemeCTCNet = None  # type: ignore[misc,assignment]
