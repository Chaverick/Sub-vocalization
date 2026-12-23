# Sub-vocalization: Silent Speech for Desk Computing

Speak to your computer at your desk—without talking out loud in front of everyone else.

This project is split into **three parts**, built in parallel so you get a working tool on Day 1 while tackling frontier hardware in parallel:

| Part | Goal | Status | Docs |
| :--- | :--- | :--- | :--- |
| **Part 1 — Quiet Voice (Shadow-Mode Lip Reader)** | Talk naturally on Day 1 for fast Voice STT while your webcam passively records 25 FPS dual-view lip clips, runs independent lip-only evaluation in the background, learns your personal confusions, and emails 30-min idle Session Reports, Daily EOD Reports, and 90/95/98/99% Milestone Alerts. | **V1 Built & Deployed on GitHub Pages + Cloudflare** | [Part 1 Research](docs/01_lip_reading_research.md) |
| **Part 2 — Neck/Jaw RF Wave Sensing** | Skin-coupled 1–2.5 GHz RF transmission through the vocal tract (oral cavity + tongue + larynx) so silent speech works even when your lips aren't visible or your mouth is barely moving. | **Research + Hardware BOM + Starter Pipeline** | [Part 2 RF Research](docs/02_rf_vocal_tract_research.md) & [Hardware Guide](part2_rf_vocal_tract/README.md) |
| **Part 3 — Multimodal Fusion & Personalization** | Combine Part 1 webcam clips + Part 2 RF spectrograms + context-aware LLM rescoring, using Part 1's dataset logger to passively label Part 2 training data. | **Planned (Hooks Built into Part 1)** | See both docs |

---

## Architecture: $0/mo GitHub Pages + Cloudflare Worker + Gmail Reports (Zero Mac Terminal)

Built on the exact same serverless stack as `Still-Rhythm` and `Select2Feedback`, so you never have to run local code or load an unpacked Chrome extension on a corporate MacBook:

- **Frontend (`https://chaverick.github.io/Sub-vocalization/`):** Calm editorial UI inspired by Still Rhythm (`Today · Progress · Settings` + pop-out Chrome **Mini-window** via Document Picture-in-Picture), auto-deployed via [`.github/workflows/deploy-pages.yml`](.github/workflows/deploy-pages.yml).
- **Backend API (`worker/`):** Cloudflare Worker + D1 SQLite database (`subvocalization-db`) handling Gemini Voice STT, 15 FPS Lip-Only Shadow Evaluation, Clean vs. Degraded Model-vs-Input Attribution, Personal Confusion Memory, and Passcode Lock — auto-migrated & deployed via [`.github/workflows/deploy-worker.yml`](.github/workflows/deploy-worker.yml).
- **Automated Emails (`scripts/send_shadow_report.py`):** GitHub Actions Gmail SMTP via [`.github/workflows/email-reports.yml`](.github/workflows/email-reports.yml):
  - **Session Usage Report** (checked every 15 min; fires after 30 min idle)
  - **Daily End-of-Day Summary** (evening cron + manual button in Progress)
  - **Immediate Milestone Alerts** (90%, 95%, 98%, 99% on unseen clean clips)

### Browser-Only Setup (3 Quick Steps — No Terminal Needed)

1. **Create D1 Database in Cloudflare Dashboard:**
   - Go to **Cloudflare Dashboard → Storage & Databases → D1 SQL Database → Create** → name it `subvocalization-db` and copy its **Database ID**.
   - Create a Cloudflare API Token (**My Profile → API Tokens → Create Token → Edit Cloudflare Workers** + D1 Edit) and copy your **Account ID** (from the dashboard sidebar).
2. **Add GitHub Repository Secrets** (`Settings → Secrets and variables → Actions → New repository secret`):
   - **Worker Deploy:** `CLOUDFLARE_API_TOKEN`, `CLOUDFLARE_ACCOUNT_ID`, `CF_D1_DATABASE_ID`
   - **Gmail Reports:** `WORKER_URL` (e.g. `https://subvocalization-api.<you>.workers.dev`), `APP_PASSCODE`, `GMAIL_ADDRESS`, `GMAIL_APP_PASSWORD`, `REPORT_TO_EMAIL`
   - Then open **Actions → Test & Deploy Cloudflare Worker → Run workflow** to deploy the Worker & run D1 migrations automatically.
3. **Add Worker Runtime Secrets in Cloudflare Dashboard** (`Workers & Pages → subvocalization-api → Settings → Variables and Secrets`):
   - `GEMINI_API_KEY` — from [Google AI Studio](https://aistudio.google.com/apikey)
   - `APP_PASSCODE` — same personal passcode you added to GitHub Secrets
   - `GITHUB_DISPATCH_TOKEN` — optional fine-grained GitHub PAT (`Contents: Read & Write` on `Chaverick/Sub-vocalization`) for instant Milestone & `"Email report now"` triggers
4. Open **`https://chaverick.github.io/Sub-vocalization/`** in Chrome, paste your Worker URL once, unlock with your passcode, and click **Mini-window** to float it over any app.

---

### Optional: Local Python / CLI Mode (For Personal Machine or Part 2 RF Experiments)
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
├── .github/workflows/
│   ├── deploy-pages.yml               # Deploys Quiet Voice UI to GitHub Pages
│   ├── deploy-worker.yml              # Tests, migrates D1 & deploys Cloudflare Worker
│   └── email-reports.yml              # 30-min idle session, Daily EOD & Milestone Gmail reports
├── chrome_extension/                  # Calm Still-Rhythm Web UI (also Chrome Side Panel compatible)
├── worker/                            # Cloudflare Worker + D1 SQLite API (TypeScript)
│   ├── wrangler.toml
│   ├── migrations/0001_init.sql
│   └── src/                           # Gemini STT + 15 FPS Lip-Only eval, metrics, D1 queries
├── scripts/
│   └── send_shadow_report.py          # Stdlib-only Gmail reporter invoked by GitHub Actions
├── docs/
│   ├── 01_lip_reading_research.md     # Dec 2026 VLM vs specialized VSR benchmarks & architecture
│   └── 02_rf_vocal_tract_research.md  # 1–2.5 GHz vocal-tract RF physics, hardware BOM & training plan
├── part1_lip_reader/                  # Optional local Python CLI, FastAPI server & MLX/FLARE backends
├── part2_rf_vocal_tract/              # LiteVNA S21 streamer, synthetic RF simulator & PyTorch CTC net
└── tests/                             # Automated Python tests (`pytest`)
```
