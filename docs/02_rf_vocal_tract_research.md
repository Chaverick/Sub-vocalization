# Part 2 Research: Neck & Vocal-Tract RF Wave Sensing (Hardware, Physics & Training)

Your intuition—*"stick something to my neck and send RF waves through my vocal cords and mouth to understand what I'm saying"*—matches one of the **most promising, physically grounded frontiers in Silent Speech Interfaces as of 2026**.

---

## 1. The Physics: Why Skin-Coupled 1–2.5 GHz RF Waves Work (And Why Distant Radar Fails)

### Contactless Radar vs. Skin-Coupled Vocal-Tract Transmission
* **Distant radar (e.g., 60 GHz on a desk):** Because of the massive dielectric impedance mismatch between air ($\varepsilon_r \approx 1$) and human skin/tissue ($\varepsilon_r \approx 35\text{–}55$), almost all RF energy reflects off the **skin surface**. It mostly sees outer lip/cheek motion—similar to a depth camera.
* **Skin-coupled RF transmission (antennas pressed to neck/jaw/cheek):** Placing small broadband antennas directly against the skin dramatically improves impedance matching, letting low-power electromagnetic waves **penetrate straight through the vocal tract** (tongue, oral cavity, pharynx, larynx).
  * As you silently move your tongue, jaw, velum, and larynx, the air-vs-tissue geometry inside your mouth and throat changes continuously.
  * In the **1.0 – 2.5 GHz** band, the head/vocal tract exhibits **Mie scattering and cavity resonance patterns** ([Blandin, Birkholz et al., TU Dresden & Altavo GmbH, *Promise-AI*, April 2026, arXiv:2604.19362](https://arxiv.org/html/2604.19362v1)).
  * Measuring the complex **transmission spectrum $S_{21}(f, t)$** (amplitude + phase across frequencies over time) produces a **"radar spectrogram"** that shifts distinctly for every vowel and consonant—even with **zero sound and a closed mouth**!

### Proven Academic & Industry Benchmarks (2022–2026)

| System / Group | Sensing Method | Frequency & Rate | Placement | Reported Results |
| :--- | :--- | :--- | :--- | :--- |
| **TU Dresden / Wagner & Birkholz** (*Sci. Reports* 2022, [PMC8913675](https://pmc.ncbi.nlm.nih.gov/articles/PMC8913675/)) | Stepped Frequency CW (SFCW) transmission $S_{21}$ | **1.0–2.5 GHz** active band (swept 1–6 GHz, 128 pts) @ **100 Hz** | 3 skin-coupled antennas: left cheek (TX), right cheek (RX2), chin (RX1) | **99.17%** multi-session, **88.87%** cross-session accuracy on 50 command words (BiLSTM); **45.6% PER** on continuous phonemes |
| **TU Dresden & Altavo GmbH (*Promise-AI*)** (Apr 2026, [arXiv:2604.19362](https://arxiv.org/html/2604.19362v1)) | MRI-validated FEM + VNA scattering matrix ($S_{21}, S_{11}$) | **1–6 GHz** at **-10 dBm** | Two **27 × 11.5 mm FR4 bow-tie PCB antennas** taped to cheeks | Validated consistent vowel-specific Mie resonance patterns across speakers |
| **Pantœnna** (CMU, UIST 2023) | Low-cost NanoVNA $S_{11} + S_{21}$ mouth-pose sensing | Swept RF @ **8.5 Hz** | Dual antennas near face/headset | 1.7–2.3 mm speech articulator tracking accuracy using off-the-shelf NanoVNA |
| **The Subvocal Company** (YC F26, Nov 2026) | Low-power Bluetooth-band (~2.4 GHz) RF wave modulation across face | ~2.4 GHz band | Smart glasses frame (no skin stickers) | Claimed ~5% WER at 120–200 WPM (unverified independently; shipping est. Q1 2027) |
| **Throat/Neck 60–160 GHz Micro-Doppler** (`mSilent`, Flexible Throat Radar) | FMCW / CW reflection off larynx & submental skin | **60–160 GHz** @ 100+ Hz | Neck/collar or desk-mounted | **~9.5% WER** on 1,000-sentence corpus (`mSilent`); captures throat/jaw motion without touching cheeks |

### Neck-Only vs. Neck + Jaw/Cheek Placement: Crucial Engineering Reality
If you stick a sensor **only on the front/side of your neck (larynx/throat)**:
* **What it sees well:** Larynx elevation, pharyngeal wall constriction, vocal-fold tension/voicing, tongue-root retraction (great for `/k, g, h, ng/`, back vowels, and voiced vs. unvoiced!).
* **What it misses:** Front tongue tip (`/t, d, s, z, l, n/`) and lip rounding/closure (`/p, b, m, f, v, o, u/`).
* **The Sweet Spot for Discreet Desk Wear:** A **flexible collar / under-jaw neckband** with **1 TX + 2 RX** antennas:
  * **TX:** Left upper neck / under-jaw angle (just below the mandible).
  * **RX1:** Submental (directly under the chin—sees the **floor of the mouth & tongue body**!).
  * **RX2:** Right upper neck / behind-jaw (sees **pharynx + rear oral cavity**!).
  * **Bonus Fusion with Part 1:** Your Part 1 webcam *already* sees the lips—so **Neck/Submental RF (tongue + pharynx + larynx) + Part 1 Webcam (lips)** gives you **100% coverage of the entire vocal tract** without sticking anything visible on your cheeks!

---

## 2. RF Safety Check (Specific Absorption Rate / SAR)

Sending RF waves through your neck/head sounds scary at first—let's check the actual physics:
* **Non-ionizing radiation:** 1–6 GHz (and 60 GHz) photons have millions of times less energy than UV/X-rays; they cannot break DNA bonds. The only physical interaction is tiny thermal heating (measured by SAR).
* **Power level needed:** Both TU Dresden (*Promise-AI* 2026) and standard NanoVNA/LiteVNA units operate around **-10 dBm to 0 dBm (0.1 mW to 1 mW)**.
* **Perspective:** A normal smartphone held directly against your ear/jaw transmits **+23 dBm to +33 dBm (200 mW to 2,000 mW)**—meaning a vocal-tract RF sensor uses **200× to 10,000× LESS power than a phone call** (and less than a Bluetooth earbud!).
* **DIY Safety Rule:** Never add an external power amplifier (PA). Keep TX power strictly **≤ 0 dBm (1 mW)** and insulate antenna copper traces from direct skin contact with medical-grade biocompatible tape (e.g., 3M 1510 / 9889) or thin silicone/kapton.

---

## 3. What Is Available Open Source vs. What You Must Build (Dec 2026 Audit)

### Available Open Source (Ready to Reuse!)
1. **Master SSI Literature Index:** [`supernaiter/silent-speech-review`](https://github.com/supernaiter/silent-speech-review) — 919 reviewed SSI papers (1994–Dec 2026), including radar/RF/UWB/EMG/VSR benchmarks.
2. **Antenna Design:** Exact dimensions published openly in **Blandin et al. (Apr 2026)** (`arXiv:2604.19362`): **27 mm × 11.5 mm bow-tie dipole on 0.8 mm FR4 PCB** (35 µm copper, feed gap 3 mm, miniature 1:1 balun + U.FL/SMA coax). Cheap to fabricate (~$5–$15 for 5 boards at JLCPCB/OSH Park).
3. **VNA & SDR Python Tooling:**
   * **LiteVNA-64 / NanoVNA** USB serial Python drivers (direct $S_{11}$/$S_{21}$ complex streaming).
   * **LibreVNA** open-source hardware + SCPI/Python API.
   * **ADALM-PLUTO (PlutoSDR)** (`pyadi-iio`) & **Infineon Radar SDK** (`ifxradarsdk` for BGT60TR13C).
4. **Silent Speech ML Architectures (Drop-in Adaptable from sEMG to RF Spectrograms!):**
   * **Gaddy & Klein (UC Berkeley):** Open-source voiced-to-silent DTW alignment + transducer/CTC code.
   * **Gowda et al. (2025/2026, `arXiv:2502.05762`):** Open-source alignment-free biosignal-to-phoneme CTC pipeline.
   * **MONA LISA (`arXiv:2403.05583`):** Cross-modal audio alignment + LLM beam rescoring (pushed silent sEMG to 12.2% WER—same recipe applies directly to RF $S_{21}$ spectrograms!).
   * **Auto-Labeling Toolchain:** **Whisper Large-v3-Turbo** + **Montreal Forced Aligner (MFA)** to automatically generate millisecond-accurate phoneme labels from your voiced recordings.

### What Is *NOT* Available Open Source (The Gap We Solve)
* **No large public English vocal-tract RF dataset exists yet.** (TU Dresden's 2022 corpus is 50 German command words; *Promise-AI* / Altavo and *The Subvocal Company* keep their open-vocab datasets and weights proprietary.)
* **Implication:** For Part 2, **your personal data-collection & self-supervised/transfer training pipeline IS the secret sauce.**

---

## 4. DIY Hardware Options (3 Tiers — From \$150 Weekend PoC to 100 Hz Continuous Speech)

| Tier | Hardware | Frequency & Sweep Rate | Approx. Cost | Best For |
| :--- | :--- | :--- | :---: | :--- |
| **Tier 1: Fast PoC (VNA)** | **LiteVNA-64** (50 kHz–6.3 GHz) + 2× custom 27×11.5 mm FR4 bow-tie PCB antennas + thin RG316/U.FL coax + 3M medical tape | **1.0–2.5 GHz** (21–31 pts) @ **~10–25 Hz** via USB CDC | **\$130–\$180** | Proving vocal-tract $S_{21}$ signal quality in 1 weekend; vowels + 20–50 isolated silent command words |
| **Tier 2: True 100 Hz Continuous Speech (SDR / Fast VNA)** | **LibreVNA** (dual-port, fast USB streaming) **OR** **ADALM-PLUTO (PlutoSDR)** running custom Python/FPGA stepped-frequency sweep across 16–32 tones in 1–2.5 GHz | **1.0–2.5 GHz** @ **50–100+ Hz** | **\$250–\$550** | Continuous phoneme-level open-vocabulary silent speech (matches TU Dresden's 100 Hz real-time target!) |
| **Tier 3: Zero-Antenna-Design Throat/Jaw Radar** | **Infineon DEMO BGT60TR13C** (17 × 12.7 mm 60 GHz 1Tx/3Rx Antenna-in-Package shield + MCU7 baseboard) clipped to a collar aimed up at chin/throat | **58–63.5 GHz FMCW** @ **100–200 Hz** | **\$180–\$260** | Fastest zero-RF-engineering setup for throat/jaw micro-motion + submental tracking (less deep tongue penetration than 1–2.5 GHz, pairs great with Part 1 camera) |

**Recommended Hardware Start:**
* If you want true **"RF waves passing through your vocal tract"** → start with **Tier 1 (LiteVNA-64 + \$10 JLCPCB bow-tie antennas)** to see live $S_{21}$ vowel shifts on screen in a weekend, then upgrade the front-end to **Tier 2 (PlutoSDR / LibreVNA)** once the ML pipeline is humming!
* If you want **zero antenna fabrication** → start with **Tier 3 (Infineon DEMO BGT60TR13C)** mounted on a soft collar/under-chin clip.

---

## 5. How We Train Part 2 (The 3-Stage Bootstrapping Loop)

Because there's no public pretrained vocal-tract RF model, we use a **3-stage training loop** that turns **30–60 minutes of your own speech** into a working personal silent-speech decoder:

### Stage 1: Voiced + RF Paired Data (Automatic Phoneme Labels!)
1. Put on the neck/jaw RF sensor + a normal desk mic.
2. Read **300–500 phonetically balanced English sentences** *out loud* (e.g., Harvard/TIMIT sentences, ~25–35 minutes total) while our script logs synchronized `rf_s21(t, freq)` + `audio(t)`.
3. Run **Montreal Forced Aligner (MFA)** on the audio to extract **exact 10 ms phoneme timestamps** automatically (zero manual labeling!).
4. Extract RF features following Wagner & Birkholz (2022):
   * Magnitude $|S_{21}(f, t)|$ + unwrapped phase $\angle S_{21}(f, t)$ across 1.0–2.5 GHz + first-order temporal deltas ($\Delta t$).
5. Train our **`RFPhonemeCTCNet`** (`part2_rf_vocal_tract/training/rf_ctc_model.py`: Conv2D spectral-temporal stem → BiGRU/Conformer → CTC loss over 39 ARPAbet phonemes).

### Stage 2: Voiced → Silent Transfer (Zero Sound!)
1. Record **100–200 silently mouthed sentences** (wearing the RF sensor + running **Part 1 webcam**!).
2. **Transfer alignment (Gaddy & Klein DTW + Part 1 visual lip alignment):** Align each silent RF sequence to your voiced recording of the same sentence (or use Part 1's lip-movement boundaries) to transfer frame-level phoneme targets, then fine-tune with **alignment-free CTC loss**.
3. **Cross-session robustness:** Record across 3–5 separate days (taking the neckband off and putting it back on) and apply frequency/amplitude/channel-shift data augmentation so small placement shifts don't break accuracy.

### Stage 3: LLM Phoneme-to-Text Rescoring (The MONA LISA Multiplier)
* Feed the **top-10 phoneme/word beam hypotheses** from `RFPhonemeCTCNet` (+ optional Part 1 lip-reader output when the camera can see you!) into **Gemini / GPT-6.3 / local Qwen LLM** with your active chat context.
* Even a raw 35–45% phoneme error rate collapses into clean, usable English sentences once an LLM resolves phonetic ambiguity!
