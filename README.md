# Sub-vocalization: Silent Speech for Desk Computing

Speak to your computer at your desk—without talking out loud in front of everyone else.

This project is split into **three parts**, built in parallel so you get a working tool on Day 1 while tackling frontier hardware in parallel:

| Part | Goal | Status | Docs |
| :--- | :--- | :--- | :--- |
| **Part 1 — Camera Lip Reader (V1)** | Keyboard-cued webcam lip reading with real-time lip-visibility guard (`"Can't see your lips"`), Gemini / OpenAI / local FLARE backends, clipboard copy, and hotkey paste into any chat box. | **V1 Built & Ready to Run** | [Part 1 Research](docs/01_lip_reading_research.md) |
| **Part 2 — Neck/Jaw RF Wave Sensing** | Skin-coupled 1–2.5 GHz RF transmission through the vocal tract (oral cavity + tongue + larynx) so silent speech works even when your lips aren't visible or your mouth is barely moving. | **Research + Hardware BOM + Starter Pipeline** | [Part 2 RF Research](docs/02_rf_vocal_tract_research.md) & [Hardware Guide](part2_rf_vocal_tract/README.md) |
| **Part 3 — Multimodal Fusion & Personalization** | Combine Part 1 webcam clips + Part 2 RF spectrograms + context-aware LLM rescoring, using Part 1's dataset logger to passively label Part 2 training data. | **Planned (Hooks Built into Part 1)** | See both docs |

---

## Quickstart: Hosted Web App (Zero Terminal Setup — Corporate Mac Friendly)

**Quiet Voice** uses a calm, minimal design inspired by Still Rhythm (`Today · Progress · Settings` + pop-out Chrome **Mini-window** via Document Picture-in-Picture), so you never need to run code locally or install an unpacked extension on a corporate laptop.

### Deploy in 2 Minutes on Railway (Browser Only)
1. Go to [railway.app](https://railway.app) → **New Project → Deploy from GitHub Repo** → pick `Chaverick/Sub-vocalization` (auto-detects [`Dockerfile`](Dockerfile) and [`railway.toml`](railway.toml)).
2. Click your service → **Volumes → Add Volume** mounted at `/app/data` (keeps your SQLite metrics & clips across redeploys).
3. Under **Variables**, add:
   * `GEMINI_API_KEY` — from [Google AI Studio](https://aistudio.google.com/apikey)
   * `APP_PASSCODE` — any private passcode to lock your personal URL
   * `SMTP_USER`, `SMTP_APP_PASSWORD`, `ALERT_TO_EMAIL` — optional Gmail App Password for **30-min Idle Session**, **Daily EOD**, and **90 / 95 / 98 / 99% Milestone** emails
4. Click **Settings → Generate Domain** and open your private HTTPS URL in Chrome!
   * Click **Mini-window** in the top-right to float a calm Speak/Copy pill over Slack, ChatGPT, or any app.

---

### Optional: Local Mac / CLI Mode
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[server,mac_m4,gemini,openai]"
cp .env.example .env
lipread serve --stt-backend mlx --backend gemini
```

---

## Repository Structure

```text
Sub-vocalization/
├── docs/
│   ├── 01_lip_reading_research.md     # Dec 2026 VLM vs specialized VSR benchmarks & architecture
│   └── 02_rf_vocal_tract_research.md  # 1–2.5 GHz vocal-tract RF physics, hardware BOM & training plan
├── part1_lip_reader/
│   ├── app.py                         # CLI + global hotkey state machine
│   ├── lip_guard.py                   # Real-time face/lip visibility, occlusion & brightness gate
│   ├── recorder.py                    # Threaded 25 FPS capture + dual-view face/mouth cropper
│   ├── clipboard_paste.py             # Cross-platform clipboard + Cmd/Ctrl+V paste controller
│   ├── dataset_logger.py              # Optional local session logger for personalization & Part 2 sync
│   └── backends/
│       ├── gemini_backend.py          # Google GenAI SDK with custom VideoMetadata(fps=15)
│       ├── openai_backend.py          # OpenAI GPT-6.3 Astra / high-FPS timestamped frame-grid backend
│       ├── flare_backend.py           # Local SOTA open-source FLARE/Auto-AVSR + LLM rescorer hook
│       └── mock_backend.py            # Offline test backend
├── part2_rf_vocal_tract/
│   ├── README.md                      # Hardware BOM, bow-tie PCB antenna spec, SAR safety & roadmap
│   ├── capture/vna_stream.py          # LiteVNA/NanoVNA S21 streamer + synthetic vocal-tract RF simulator
│   └── training/rf_ctc_model.py       # S21 spectrogram feature extractor + PyTorch CTC phoneme network
└── tests/                             # Automated tests (run with `pytest`)
```
