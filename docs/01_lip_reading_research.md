# Part 1 Research: Camera Lip Reading with Frontier VLMs & Specialized VSR (Dec 2026)

## 1. The December 2026 Reality Check: Gemini & ChatGPT (GPT-6.3 Astra) vs. Specialized VSR

In December 2026, viral clips of **OpenAI GPT-6.3 Astra** (released Dec 11, 2026 with native audio/video understanding and the `video_read` tool) and **Gemini 3/4** made it look like frontier multimodal models had solved zero-shot lip reading overnight.

Controlled blind tests painted a much sharper—and far more useful—engineering picture:

### Blind Test Benchmark (Alex Volkov / ThursdAI, Dec 16, 2026)
*Test: 53 seconds of spoken video with audio completely stripped (184 ground-truth words).*

| System / Pipeline | Word Accuracy | Notes |
| :--- | :---: | :--- |
| **GPT-6.3 Astra (standalone, zero tools)** | **8.2%** (15/184) | Hallucinates plausible-sounding sentences; Peter Gostev got ~33% in another test |
| **MSP-VSR** (specialized open VSR) | 28.3% | Older visual-only baseline |
| **Auto-AVSR** (`mpc001/auto_avsr`) | 50.5% | Classic open-source baseline (19.1% WER on clean LRS3) |
| **FLARE-LLM Large** (`jxzhanggg/FLARE`, Oct 2026) | 56.0% | Dual face+lip stream + Qwen-2.5-7B LoRA decoder |
| **FLARE Large** (`jxzhanggg/FLARE`, Oct 2026) | **60.9%** | **New #1 open-source VSR model** (13.2% WER LRS3, 11.7% LRS2, 34.3% WildVSR) |
| **GPT-6.3 Astra + 4 Specialized VSR Models** | **71.7%** (135/184) | **+10.8% jump over the best standalone model!** Frontier LLM acts as director/rescorer over VSR hypotheses |

### Key Takeaways That Shape Our V1 Architecture

1. **Why raw VLMs struggle alone—and how to make them MUCH better for V1:**
   * **Frame Rate Trap:** By default, **Gemini API samples video at 1 FPS** (and Gemini Live API is capped at 1 FPS). Normal English is ~4 syllables / ~12–15 phonemes per second—at 1 FPS, 90% of lip shapes vanish between frames!
     * **Our Fix:** Explicitly set `VideoMetadata(fps=15)` (or up to 24 FPS) in the `google-genai` SDK on short clips (<15 seconds), and for OpenAI send a **high-FPS timestamped mouth-crop contact-sheet grid** (e.g. 12–16 FPS) so every single consonant closure and vowel opening is visible.
   * **Tiny Mouth Pixels + Dim Desk Lighting:** On a typical laptop webcam, the mouth occupies <3% of frame pixels and averages brightness 20–50/255 (vs. ~86/255 on broadcast TED Talks).
     * **Our Fix:** Generate a **Dual-View video** (side-by-side: full face on the left + 2× zoomed, contrast/brightness-normalized mouth ROI on the right). This directly mirrors **FLARE's** key architectural discovery (Oct 2026, [arXiv:2610.19559](https://arxiv.org/html/2610.19559v1)): combining *full-face dynamics* (jaw drop, cheeks, eyebrows) with *high-res lip ROI* dramatically improves phoneme discrimination!
   * **Hallucination When Lips Aren't Visible:** If you ask an LLM *"What am I saying?"* on an occluded or dark video, it will confidently invent a fluent sentence.
     * **Our Fix (`LipGuard`):** Gate recording and transcription locally with real-time face/lip landmark detection. If your lips aren't clearly visible (`visible_ratio < 0.40`, face missing, extreme head turn, or hand over mouth), the app immediately alerts: **`"Can't see your lips — couldn't read."`**

2. **Why our V1 has a pluggable upgrade path to the 71.7%+ Ensemble:**
   * **Stage 1A (Today, Zero GPU, 2-minute setup):** Run `lipread run --backend gemini` (or `--backend openai`) using our high-FPS dual-view video + `LipGuard` + structured anti-hallucination prompt. Instant, zero local GPU required, great for testing the hotkey → clipboard → paste workflow immediately.
   * **Stage 1B (Upgrade when you want maximum accuracy, requires local/cloud GPU):** Plug in **FLARE Large** (`https://github.com/jxzhanggg/FLARE`, Oct 2026) and/or **USR 2.0** (`https://github.com/ahaliassos/usr2`, ICLR 2026, MIT license) via `part1_lip_reader/backends/flare_backend.py`, and use Gemini/GPT-6.3 as the **LLM rescorer** over the VSR candidate beams + dual-view video.

---

## 2. Physics Limits of Camera Lip Reading (Why We Need Part 2 in Parallel!)

Even the best camera lip reader in the world faces three hard physical ceilings:

1. **Homophenes (~60% of sounds look identical on the lips):**
   * `/p/`, `/b/`, `/m/` produce identical lip closures (*pat / bat / mat*).
   * `/k/`, `/g/`, `/ng/`, `/h/` happen at the back of the tongue/velum—completely invisible to any camera.
   * Voicing (vocal fold vibration: `/s/` vs `/z/`, `/f/` vs `/v/`, `/t/` vs `/d/`) is invisible.
2. **The "Silent Lombard Effect":**
   * When people mouth words *silently* without airflow, jaw opening and lip excursion shrink compared to voiced training videos (LRS2/LRS3/VoxCeleb2). Over-articulating slightly helps V1 accuracy, but can look awkward in an office.
3. **Line-of-Sight Dependency:**
   * Look down at your notebook, sip coffee, rest your chin on your hand, or turn toward a second monitor—and the camera goes blind.

**This is exactly why Part 2 (Neck/Jaw RF Waves) is the ideal companion:** RF waves at 1–2.5 GHz pass *through* your tissue and directly sense your **tongue, soft palate, oral cavity volume, and throat/larynx**—seeing the exact 60% of speech that cameras are physically blind to!

---

## 3. Open-Source VSR Models Worth Plugging into Part 1

| Model | Release | License / Repo | LRS3 WER | WildVSR WER | Key Feature |
| :--- | :---: | :--- | :---: | :---: | :--- |
| **FLARE / FLARE-LLM** | Oct 2026 | [`jxzhanggg/FLARE`](https://github.com/jxzhanggg/FLARE) ([arXiv:2610.19559](https://arxiv.org/html/2610.19559v1)) | **13.2%** | **34.3%** | Whisper-distilled dual face+lip ConvNeXt-Conformer; optional Qwen-2.5-7B LoRA |
| **USR 2.0 Huge** | Feb 2026 (ICLR) | [`ahaliassos/usr2`](https://github.com/ahaliassos/usr2) (MIT) | **17.6%** | ~39.9% | Single unified ASR / VSR / AVSR model; strong with small beam sizes |
| **VALLR** | ICCV 2025 | [arXiv:2503.21408](https://arxiv.org/html/2503.21408v2) | 18.7% | — | Visual phoneme prediction → LLM word reconstruction |
| **Auto-AVSR** | 2023 | [`mpc001/auto_avsr`](https://github.com/mpc001/auto_avsr) | 19.1% | — | Easiest turnkey PyTorch inference baseline |


---

## 4. Lessons from Real-World Late-2026 Live Systems (What Actually Moves the Needle)

Comparing three real-world late-2026 local Mac lip-reading builds — the **Dual-Camera MLX Cascade** (Auto-AVSR + FLARE + FLARE-LLM + 136 KB personal adapter), **[`amywork777/lipflow`](https://github.com/amywork777/lipflow)**, and **[`texjer/superlips`](https://github.com/texjer/superlips)** — reveals **eight concrete engineering tricks** we should adopt directly into our Part 1 architecture:

1. **Tiny Personal Adapter (20–24 Sentences, 136 KB) Cuts Errors 3×:**
   * Mouthing just **20–24 calibration sentences** (keeping 6–8 held out as an automatic validation gate so the personalized adapter is only activated if it beats the stock model) dropped quick-review errors from **6 → 2** on held-out test sentences.
2. **Tiered 3-Stage Cascade (Fast → Quick → Deep Review):**
   * *Pass 1 (instant overlay):* Auto-AVSR + tiny local LM (Qwen 0.5B) ranking top-10 beams.
   * *Pass 2 (quick commit):* **FLARE** + personal adapter.
   * *Pass 3 (deep disambiguation):* **FLARE-LLM (7B)** or Gemini/GPT rescorer over the full utterance + visual evidence (fixing homophene mistakes like *"dropped my knees"* → *"dropped my keys"*).
3. **Dual-Angle Camera (Front + Side/45° Profile):**
   * A single frontal webcam flattens lip protrusion (`/oo, w, sh, ch/`) and jaw depth. Synchronizing a front camera + side camera (cropped to 88×88 or 96×96 @ 25 FPS) gives dramatically stronger 3D lip kinematics — and pairs naturally with Part 2's neck/jaw RF sensor later!
4. **0.4 s Post-Release Tail Buffer:**
   * Keep filming for **400 ms after releasing/stopping the hotkey** — VSR models need the closing lip frames of the final syllable to avoid clipping the last word.
5. **Stabilized Mean-Face Warp + Motion Gating:**
   * Smooth landmarks, affine-warp each frame onto a canonical mean face before cropping `88×88` / `96×96` @ 25 FPS, and **never feed motionless lip segments to the model** (when lips are still, VSR models hallucinate fluent sentences).
6. **30-Second Passive In-Field Correction Feedback Loop (from `Lipflow`):**
   * After pasting text into a chat box, watch for edits over the next ~30 seconds (or allow 1-click inline edits in our HUD/Side Panel) and automatically save `(mouth_clip, corrected_text)` for the next personal adapter round!
7. **Viseme / Homophene Custom-Word Swapper (from `Superlips`):**
   * Map custom proper nouns / coding terms (`git`, `pytest`, teammate names, project names) to their viseme classes (`P/B/M`, `T/D/N`, `F/V`) so visually identical misrecognitions swap cleanly even before the LLM runs.
8. **Optional "Whisper Mode" (Audio-Visual Fusion) Escape Hatch:**
   * In `Lipflow`, adding a barely audible soft whisper alongside lip video via Auto-AVSR's AVSR checkpoint dropped real-world WER from **31.9% → 6.9%** — great as a toggleable "ultra-accurate mode" when you're not in a dead-silent library.
