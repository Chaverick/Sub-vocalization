"""RF vocal-tract transmission (S21) acquisition for LiteVNA-64 + synthetic simulator.

Measures complex transmission spectra S21(f, t) across 1.0 - 2.5 GHz (the vocal-tract
Mie-scattering sweet spot validated by Wagner/Birkholz 2022 and Blandin et al. 2026).

Includes:
  1. `LiteVNAStreamer`: USB CDC binary-protocol streamer for LiteVNA-64 / NanoVNA-V2 (SAA2).
  2. `SyntheticVocalTractRFStreamer`: Physically-inspired 100 Hz S21 simulator for developing
     and unit-testing the feature extraction + CTC training pipeline before hardware arrives.
"""

from __future__ import annotations

import struct
import time
from dataclasses import dataclass
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np


@dataclass
class RFTransmissionSweep:
    """One timestamped frequency sweep of vocal-tract RF transmission S21."""

    timestamp_s: float
    freqs_hz: np.ndarray  # shape: (n_freqs,)
    s21_complex: np.ndarray  # shape: (n_rx_channels, n_freqs), complex64/complex128
    label: str = ""


class LiteVNAStreamer:
    """Minimal USB CDC streamer for LiteVNA-64 / NanoVNA-V2 (SAA2 register protocol).

    Protocol summary (LiteVNA / NanoVNA-V2):
      - Virtual serial port over USB CDC (115200+ baud; USB ignores baud rate)
      - Write 8-byte register: [0x23, addr, <uint64 LE>]
        - 0x00: sweepStartHz
        - 0x10: sweepStepHz
      - Write 2-byte register: [0x21, addr, <uint16 LE>]
        - 0x20: sweepPoints
        - 0x22: valuesPerFrequency (set to 1 for max frame rate)
      - Read FIFO (0x30): [0x18, 0x30, count] -> each entry is 32 bytes containing
        int32 fwd0Re, fwd0Im, rev0Re, rev0Im, rev1Re, rev1Im, uint16 freqIndex, 6B pad.
        S21 = (rev1Re + 1j*rev1Im) / (fwd0Re + 1j*fwd0Im).
    """

    def __init__(
        self,
        port: str,
        start_hz: int = 1_000_000_000,
        stop_hz: int = 2_500_000_000,
        n_points: int = 31,
        timeout_s: float = 1.0,
    ) -> None:
        self.port = port
        self.start_hz = int(start_hz)
        self.stop_hz = int(stop_hz)
        self.n_points = int(n_points)
        self.timeout_s = timeout_s
        self.freqs_hz = np.linspace(self.start_hz, self.stop_hz, self.n_points, dtype=np.float64)
        self._ser = None

    def open(self) -> None:
        try:
            import serial  # type: ignore
        except ImportError as exc:
            raise ImportError("Install pyserial for LiteVNA streaming: pip install pyserial") from exc

        self._ser = serial.Serial(self.port, baudrate=115200, timeout=self.timeout_s)
        # Reset protocol state (8 zero bytes)
        self._ser.write(b"\x00" * 8)
        time.sleep(0.05)
        self._ser.reset_input_buffer()

        step_hz = int((self.stop_hz - self.start_hz) // max(self.n_points - 1, 1))
        self._write_u64(0x00, self.start_hz)
        self._write_u64(0x10, step_hz)
        self._write_u16(0x20, self.n_points)
        self._write_u16(0x22, 1)  # 1 sample per freq for maximum sweep FPS

    def close(self) -> None:
        if self._ser is not None:
            self._ser.close()
            self._ser = None

    def read_sweep(self) -> RFTransmissionSweep:
        """Read one full S21 sweep across [start_hz, stop_hz]."""
        if self._ser is None:
            raise RuntimeError("Call open() before read_sweep().")

        # Clear FIFO before requesting a fresh sweep
        self._ser.write(bytes([0x20, 0x30, 0x00]))
        s21 = np.zeros((1, self.n_points), dtype=np.complex64)
        remaining = self.n_points
        while remaining > 0:
            batch = min(remaining, 64)
            self._ser.write(bytes([0x18, 0x30, batch]))
            raw = self._ser.read(batch * 32)
            if len(raw) < batch * 32:
                raise TimeoutError("Timed out reading S21 sweep packets from LiteVNA.")
            for i in range(batch):
                chunk = raw[i * 32 : (i + 1) * 32]
                fwd_re, fwd_im, _r0_re, _r0_im, r1_re, r1_im, freq_idx = struct.unpack("<iiiiiiH", chunk[:26])
                if 0 <= freq_idx < self.n_points:
                    denom = complex(fwd_re, fwd_im)
                    s21[0, freq_idx] = complex(r1_re, r1_im) / denom if abs(denom) > 1e-9 else 0j
            remaining -= batch

        return RFTransmissionSweep(
            timestamp_s=time.monotonic(),
            freqs_hz=self.freqs_hz.copy(),
            s21_complex=s21,
        )

    def _write_u64(self, addr: int, val: int) -> None:
        self._ser.write(struct.pack("<BBQ", 0x23, addr, val))  # type: ignore[union-attr]

    def _write_u16(self, addr: int, val: int) -> None:
        self._ser.write(struct.pack("<BBH", 0x21, addr, val))  # type: ignore[union-attr]


# Distinct synthetic Mie-resonance dip centers (in GHz) for canonical vocal-tract shapes
_SYNTHETIC_RESONANCES_GHZ: Dict[str, Tuple[float, float]] = {
    "SIL": (1.50, 2.10),
    "AA": (1.28, 1.92),  # open jaw /a/
    "IY": (1.72, 2.30),  # high front tongue /i/
    "UW": (1.18, 1.76),  # rounded lips + high back tongue /u/
    "P": (1.42, 2.02),   # bilabial closure
    "K": (1.60, 2.22),   # velar back-tongue closure (invisible to cameras!)
    "S": (1.82, 2.38),   # alveolar fricative
}


class SyntheticVocalTractRFStreamer:
    """Generates realistic multi-channel S21(f, t) sweeps over 1.0 - 2.5 GHz at 100 Hz.

    Useful for verifying DSP feature extraction, dataset storage, and PyTorch CTC training
    in parallel while waiting for physical VNA / SDR hardware.
    """

    def __init__(
        self,
        start_hz: float = 1.0e9,
        stop_hz: float = 2.5e9,
        n_freqs: int = 64,
        n_rx: int = 2,
        sweep_hz: float = 100.0,
        noise_std: float = 0.015,
        seed: int = 42,
    ) -> None:
        self.freqs_hz = np.linspace(start_hz, stop_hz, n_freqs, dtype=np.float64)
        self.n_rx = n_rx
        self.sweep_hz = sweep_hz
        self.noise_std = noise_std
        self._rng = np.random.default_rng(seed)

    def simulate_sequence(
        self,
        phonemes: List[str],
        frames_per_phoneme: int = 12,
        session_offset_ghz: float = 0.0,
    ) -> List[RFTransmissionSweep]:
        """Generate a continuous S21 trajectory for a sequence of phonemes."""
        freqs_ghz = self.freqs_hz / 1e9
        sweeps: List[RFTransmissionSweep] = []
        frame_idx = 0

        for idx, ph in enumerate(phonemes):
            f1, f2 = _SYNTHETIC_RESONANCES_GHZ.get(ph, _SYNTHETIC_RESONANCES_GHZ["SIL"])
            next_ph = phonemes[min(idx + 1, len(phonemes) - 1)]
            nf1, nf2 = _SYNTHETIC_RESONANCES_GHZ.get(next_ph, _SYNTHETIC_RESONANCES_GHZ["SIL"])

            for step in range(frames_per_phoneme):
                # Smooth coarticulation transition over final 30% of phoneme
                alpha = max(0.0, (step / max(frames_per_phoneme - 1, 1) - 0.7) / 0.3)
                c1 = (1 - alpha) * f1 + alpha * nf1 + session_offset_ghz
                c2 = (1 - alpha) * f2 + alpha * nf2 + session_offset_ghz

                s21 = np.zeros((self.n_rx, len(freqs_ghz)), dtype=np.complex64)
                for ch in range(self.n_rx):
                    # Tissue attenuation increases with frequency (1.0 -> 2.5 GHz)
                    base_att = np.exp(-1.15 * (freqs_ghz - 0.8))
                    # Channel-specific resonance notches caused by vocal-tract geometry
                    ch_shift = 0.06 * ch
                    dip1 = 0.55 * np.exp(-0.5 * ((freqs_ghz - (c1 + ch_shift)) / 0.11) ** 2)
                    dip2 = 0.40 * np.exp(-0.5 * ((freqs_ghz - (c2 - ch_shift)) / 0.14) ** 2)
                    mag = np.clip(base_att * (1.0 - dip1 - dip2), 0.02, 1.0)
                    phase = -2.0 * np.pi * (0.45 + 0.12 * ch + 0.05 * c1) * freqs_ghz
                    noise = self._rng.normal(0.0, self.noise_std, size=freqs_ghz.shape) + (
                        1j * self._rng.normal(0.0, self.noise_std, size=freqs_ghz.shape)
                    )
                    s21[ch] = (mag * np.exp(1j * phase) + noise).astype(np.complex64)

                sweeps.append(
                    RFTransmissionSweep(
                        timestamp_s=frame_idx / self.sweep_hz,
                        freqs_hz=self.freqs_hz.copy(),
                        s21_complex=s21,
                        label=ph,
                    )
                )
                frame_idx += 1

        return sweeps

    def stream_forever(self, phonemes: List[str]) -> Iterator[RFTransmissionSweep]:
        while True:
            for sw in self.simulate_sequence(phonemes):
                yield sw
