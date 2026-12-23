# Part 2: Neck & Vocal-Tract RF Wave Sensing (Parallel Hardware + ML Track)

See [docs/02_rf_vocal_tract_research.md](../docs/02_rf_vocal_tract_research.md) for the complete physics, safety (SAR), open-source audit, and 3-stage training loop.

## Hardware Shopping List (Pick One Starting Tier)

### Tier 1 — Fastest Weekend Proof of Concept (~\$130–\$180)
Goal: Measure live 1.0–2.5 GHz $S_{21}$ vocal-tract transmission shifts on your PC and classify vowels + 20–50 silent command words.
1. **LiteVNA-64** (50 kHz – 6.3 GHz portable 2-port VNA, ~\$120).
2. **2× Compact FR4 Bow-Tie Antennas** (order 5 boards from JLCPCB for ~\$10):
   * Based on [Blandin et al. (Apr 2026), arXiv:2604.19362](https://arxiv.org/html/2604.19362v1): **27 mm × 11.5 mm** bow-tie dipole on **0.8 mm FR4** (35 µm copper, 3 mm feed gap) + miniature **1:1 RF balun** (e.g., Johanson 2450BL15B050 or Mini-Circuits TCM1-63AX+) + U.FL/SMA connector.
3. **2× Thin flexible SMA-to-U.FL coax cables** (RG178 / 1.13 mm micro-coax, ~\$12).
4. **Biocompatible double-sided skin tape** (3M 1510 or 3M 9889, ~\$15) or a soft elastic neck/jaw strap.

> **Safety Rule:** Keep transmit power strictly **≤ 0 dBm (1 mW)** (LiteVNA/NanoVNA defaults are ~-10 to -2 dBm — 1,000× weaker than a smartphone call). Never attach an external power amplifier, and always insulate antenna copper from skin with medical tape or thin kapton/silicone.

### Tier 2 — Real-Time 100 Hz Continuous Phoneme Speech (~\$250–\$550)
Goal: Reach the **100 Hz sweep rate** needed for fast consonants and continuous open-vocabulary dictation.
* **LibreVNA** (open-source 2-port VNA with fast USB streaming, ~\$500) **OR** **ADALM-PLUTO (PlutoSDR)** (~\$230) programmed via `pyadi-iio` to hop across 16–32 tones in 1.0–2.5 GHz at 50–100+ Hz.

### Tier 3 — Zero-Antenna-Design Neck/Collar Radar (~\$180–\$260)
Goal: Skip PCB antenna design completely.
* **Infineon DEMO BGT60TR13C** (17 × 12.7 mm 60 GHz 1Tx/3Rx Antenna-in-Package radar shield + MCU7 baseboard) clipped to a collar aimed up at the throat/under-chin skin (100+ Hz micro-Doppler, best paired with Part 1 webcam for full mouth+throat coverage).

---

## Starter Code Included Here
* `capture/vna_stream.py`: USB serial driver skeleton for **LiteVNA-64 / NanoVNA-V2** ($S_{21}$ complex sweeps over 1.0–2.5 GHz) + a **Synthetic Vocal-Tract RF Simulator** so you can develop and test the DSP + ML pipeline before hardware arrives.
* `training/rf_ctc_model.py`: Wagner & Birkholz (2022) $S_{21}$ feature extractor (`[log|S21|, unwrapped phase, Δmag, Δphase]` with per-session z-score normalization) + PyTorch `RFPhonemeCTCNet` (Conv2D + BiGRU + CTC over 39 ARPAbet phonemes).
