# Privacy-First Video PII Redactor (`redact_video_pii.py`)

A **privacy-first, 100% offline** Python CLI for Windows 11 that detects and redacts Personally Identifiable Information (PII) from `.mp4` screen recordings **locally on your workstation**—paired with a **Google Antigravity Agent Skill** and **Gemini** verification over the privacy-safe audit JSON and redacted video.

Built for educators, engineers, and developer advocates working with bilingual (English + Traditional Chinese) portal recordings, the local pipeline combines:

- **OpenCV** frame streaming with **static-frame reuse** and crash-safe JSONL checkpoint/resume
- **RapidOCR v3+ (`PP-OCRv5`)** (default, unified Traditional/Simplified Chinese + English ONNX) with cross-platform CPU `onnxruntime`, automatic NVIDIA CUDA GPU probing (`server` on GPU / `mobile` on CPU), legacy `rapidocr-onnxruntime` (`PP-OCRv4`) fallback—or optional **Tesseract OCR** (`eng` + `chi_tra`)
- **Microsoft Presidio** (offline spaCy NER + built-in Luhn `CREDIT_CARD`, Mod-97 `IBAN_CODE`, and non-loopback `IP_ADDRESS`) extended with custom recognizers (`VTC_STUDENT_ID`, `HK_ROMANIZED_NAME`, `ZH_PERSON`, Mod-11 `HKID`, `US_SSN`, `GOV_ID`, `SECRET_KEY`, `DATE_OF_BIRTH`, `STREET_ADDRESS`, optional `VTC_MODULE_CODE`, and `CUSTOM_TERM`)
- **OpenCV visual detectors**: `QR_CODE` redaction (ON by default via `cv2.QRCodeDetector`, disable with `--no-redact-qr`) and optional `FACE` redaction (OFF by default via Haar cascade, enable with `--redact-faces`)
- **Optional in-process Gemma 4 guard** (`--llm-guard`): **Google ADK** driving a small Gemma model on **LiteRT-LM** inside the CLI process, as a second pass over OCR text
- **Optional surgical voice PII filter** (`--redact-audio`): 100% local **Google ADK + LiteRT-LM + Gemma 4 E2B native audio** (unified multimodal adapter with 12-turn conversation reuse, zero Whisper needed, scrubbed ADK spans under `--trace`) to mute or 1 kHz-bleep spoken PII segments
- **FFmpeg** interval-merged solid-bar rendering (`h264_nvenc` auto-probe with `libx264` fallback) preserving resolution and copying audio by default (or surgically muting/bleeping via `--redact-audio`, or stripping audio via `--mute-audio` / `-an`)
- **Google Antigravity Agent Skill** ([`.agents/skills/video-pii-redactor/SKILL.md`](.agents/skills/video-pii-redactor/SKILL.md)) for guided pre-flight checks, strict PII guardrails, **Gemini** audit JSON reasoning and multimodal `read_file` verification, and fast `--segments-json` re-rendering

> **Read the engineering deep dives:**
> - [Part 1 — Privacy-First Video PII Redaction with Google Antigravity and Gemini](docs/devto_google_developer_blog.md) ([Dev.to](https://dev.to/gde/privacy-first-video-pii-redaction-with-google-antigravity-and-gemini-5fa3))
> - [Part 2 — Hardening Video PII Redaction with Gemma 4, Google ADK, and LiteRT-LM](docs/devto_google_developer_blog_2.md) ([Dev.to](https://dev.to/gde/hardening-video-pii-redaction-with-gemma-4-google-adk-and-litert-lm-33f8))
> - [Part 3 — Privacy-Safe Observability for Local AI with OpenTelemetry, Google ADK, and Perfetto](docs/devto_google_developer_blog_3.md) ([Dev.to](https://dev.to/gde/privacy-safe-observability-for-local-ai-with-opentelemetry-google-adk-and-perfetto-3ao))
> - [Part 4 — Zero-Egress Multimodal Video PII Redaction with Gemma 4 E2B on LiteRT-LM](https://dev.to/gde/zero-egress-multimodal-video-pii-redaction-with-gemma-4-e2b-on-litert-lm-3gdh)
> - [Part 5 — Scaling Local Google ADK Multi-Agent Video Pipelines](https://dev.to/gde/scaling-local-google-adk-multi-agent-video-pipelines-live-adk-web-streaming-gpu-vram-eviction--2ii7)

---

## Architecture

![Architecture Diagram](docs/assets/architecture_gcp_style.png)

Raw unredacted video pixels stay on your local machine from decode through FFmpeg encode. **Google Antigravity** orchestrates the local CLI via `SKILL.md`, and **Gemini** inspects only the privacy-safe `AuditReport` JSON (zero raw PII text) and the redacted `.mp4` via `read_file` to catch false positives or missed boxes before fast `--segments-json` re-rendering.

To handle high-framerate screen recordings efficiently without missing small edits, full-frame mode defaults to **`--static-mode tile`**: it compares consecutive `960×540` BGR frames across an `8×6` tile grid (max-channel absdiff so colored text never loses contrast), skips unchanged frames, runs **Dirty-ROI partial OCR** when only a small region changed (`<= 35%` of tiles), applies **retroactive static-run backfill** on periodic `--static-refresh-frames` checks, and bridges **1-frame motion/flicker gaps** between matching boxes. Use `--static-mode legacy` for the older `320×180` grayscale check or `--static-mode off` to OCR every frame.

![Static-Frame Reuse Flow](docs/assets/static_frame_reuse_flow.png)

### Google ADK Multi-Agent Architecture (`adk_redactor/`)

The pipeline is also exposed as an idiomatic **Google ADK** multi-agent workflow at [`adk_redactor/agent.py`](adk_redactor/agent.py) (`root_agent`, ready for live browser inspection with **`.\\.venv\\Scripts\\adk.exe web`** — zero heavy model loading at import time):

- **`SequentialAgent` (`video_pii_redaction_workflow`)** orchestrating:
  1. **`BaseAgent` (`intake_config_agent`)** — Parses the `.mp4` path (quoted or unquoted Windows paths with spaces) and optional CLI flags from chat input, reads video header metadata, and shows a usage guide if no valid `.mp4` is supplied.
  2. **`ParallelAgent` (`multimodal_scan_stage`)** — Runs `video_ocr_guard_agent` || `audio_pii_agent` concurrently when `--redact-audio` and `--parallel-audio` are enabled (and the cached `parallel` probe confirms speedup; otherwise runs sequentially).
  3. **`BaseAgent` (`ffmpeg_render_agent`)** — Renders `<name>_redacted.mp4` and `<name>_redaction_report.json` from `session.state`.
  4. **`LoopAgent` (`self_heal_verify_loop`, `--self-heal`, `max_iterations=2`)** — Runs `vlm_qa_agent` (exits cleanly via `escalate=True` when zero frames are flagged) → `redaction_refiner_agent` (targeted `2.0×` high-sensitivity re-OCR + adjacent-frame `f-1`/`f+1` check + fast `--segments-json` re-render) → targeted re-verify of only previously flagged frames.
- **Shared ADK Model Callbacks**: `before_model_callback` enforces the strict offline-only model policy (blocks remote `http://`/`https://` URLs) and short-circuits LiteRT-LM on cache hits; `after_model_callback` tracks JSON validation / parse-failure counts without logging any raw PII or binary payload.
- **Live Stage Progress Banners**: Rich `[Stage 1/N]` banners display the active ADK agent name, backend, elapsed time, and counts throughout execution.

#### Live Browser Execution (`adk web`)

Launch the local ADK web UI to run the **real** end-to-end pipeline and watch frame-by-frame OCR, chunk-by-chunk audio PII, FFmpeg milestone, and VLM-frame ADK `Event`s stream live without freezing:

```powershell
.\.venv\Scripts\adk.exe web
```

1. Select **`adk_redactor`** in the left dropdown.
2. Paste a local `.mp4` path plus any optional flags, for example:
   ```text
   .\lecture_recording.mp4 --ocr-model mobile --sample-fps 2.0 --llm-guard --redact-audio --self-heal
   ```
3. Watch live privacy-safe `Event`s stream continuously across `intake_config_agent`, `video_ocr_guard_agent`, `audio_pii_agent`, `ffmpeg_render_agent`, and `vlm_qa_agent` (zero raw PII text, PNG bytes, WAV bytes, or transcripts ever appear in events or `session.state`).

---

## Setup (Windows 11)

### 1. Python Virtual Environment & Offline NLP Model

Python **3.10–3.12** is recommended for prebuilt spaCy / Presidio wheels. Use **3.11 or 3.12** if you want the optional `--llm-guard` (its dependencies require 3.11+).

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Download one spaCy English model once during setup so runtime stays 100% offline.
# At runtime, the script automatically picks: en_core_web_lg > en_core_web_md > en_core_web_sm.
python -m spacy download en_core_web_sm
# Optional (higher NER accuracy):
# python -m spacy download en_core_web_lg
```

At runtime, [`redact_video_pii.py`](redact_video_pii.py) enforces `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`.

### 2. OCR Engine (`rapidocr` default, or `tesseract` fallback)

#### RapidOCR (Default — Recommended for Dense UI Tables)

`rapidocr>=3.0.0` (**`PP-OCRv5`**, unified Traditional/Simplified Chinese + English) and `onnxruntime>=1.19.0` are installed via [`requirements.txt`](requirements.txt) and run on **CPU out of the box** across **Windows, macOS, and Linux (x64 & ARM64)**. If `rapidocr` v3 is not installed, the script automatically falls back to legacy `rapidocr-onnxruntime` (`PP-OCRv4`).

> **One-time model cache:** On first run, `rapidocr` v3 downloads the `PP-OCRv5` ONNX weights once (~15 MB for `mobile`, ~165 MB for `server` — cached locally inside the package) so all subsequent runs stay 100% offline.

For **optional NVIDIA GPU acceleration**, check your CUDA version with `nvidia-smi` and `nvcc --version`, then swap `onnxruntime` for `onnxruntime-gpu` (`--ocr-model auto` automatically selects `server` on CUDA GPU and `mobile` on CPU):

- **CUDA 12.x** (e.g., 12.6):
  ```powershell
  pip uninstall -y onnxruntime
  pip install "onnxruntime-gpu==1.22.0" nvidia-cudnn-cu12
  ```
- **CUDA 13.x**:
  ```powershell
  pip uninstall -y onnxruntime
  pip install onnxruntime-gpu
  ```
- **No NVIDIA GPU / no CUDA:** Keep the default CPU `onnxruntime` from `requirements.txt`.

On Windows, the script automatically adds pip-installed `nvidia\*\bin` and system CUDA Toolkit `bin` directories to the DLL search path, probes `CUDAExecutionProvider`, and cleanly falls back to CPU if CUDA is unavailable. Pass `--no-gpu` to force CPU-only execution.

#### Tesseract OCR (Optional Fallback: `eng` + `chi_tra`)

1. Install Tesseract for Windows (e.g., `winget install UB-Mannheim.TesseractOCR`).
2. Ensure Traditional Chinese (`chi_tra`) traineddata is installed (select it during setup, or download `chi_tra.traineddata` from `tesseract-ocr/tessdata_fast` into `C:\Program Files\Tesseract-OCR\tessdata\chi_tra.traineddata`).
3. Verify both languages are available:
   ```powershell
   tesseract --list-langs
   # Expected output includes: chi_tra, eng
   ```
   *(If `chi_tra` is missing, the script logs a warning and falls back to `eng` only.)*

### 3. FFmpeg (`h264_nvenc` / `libx264`)

Ensure `ffmpeg.exe` is on your `PATH`:

```powershell
winget install Gyan.FFmpeg
ffmpeg -version | Select-Object -First 1
```

When `--gpu` is enabled (default), the script probes `h264_nvenc` using a `256×256` null frame and automatically falls back to `libx264` if NVENC is unavailable. It also auto-detects `-filter_complex_script` vs `-/filter_complex` for FFmpeg 8/9+ compatibility.

### 4. Optional: In-Process Gemma Guard (Google ADK + LiteRT-LM)

`--llm-guard` adds a second pass over the OCR text with **Gemma 4 E2B**. The model runs inside the CLI process on **LiteRT-LM** (Google AI Edge) and is orchestrated by **Google ADK**—no model server, no extra process, and no network at run time. Prebuilt `litert-lm-api` wheels are published for Windows x64 / ARM64, Linux, and macOS (Apple silicon).

```powershell
# Requires Python 3.11 or 3.12 in the venv
pip install google-adk litert-lm-api litert-lm

# One-time model download (~2.6 GB) into %USERPROFILE%\.litert-lm\models\gemma-4-E2B-it\
litert-lm import --from-huggingface-repo litert-community/gemma-4-E2B-it-litert-lm gemma-4-E2B-it.litertlm gemma-4-E2B-it
litert-lm list

python redact_video_pii.py .\demo_recording.mp4 --no-person --llm-guard
```

- If Hugging Face asks for authentication, set `$env:HF_TOKEN` or pass `--huggingface-token` to `litert-lm import`.
- `--llm-guard-model` also accepts a path such as `D:\models\gemma-4-E2B-it.litertlm`. Set `LITERT_LM_DIR` if your models live outside the default folder.
- The backend is chosen automatically: when an NVIDIA GPU is detected (the same detection used for CUDA OCR and NVENC), the guard opens the LiteRT-LM GPU backend, proves it with one tiny generation, and falls back to CPU if anything fails. `--no-gpu` forces CPU. The backend actually used is printed at start-up and recorded in the report.
- Findings are added as `LLM_PII` boxes. The guard never removes a regex/Presidio detection, and each distinct OCR line is sent to the model only once.

#### Customising what the guard looks for (`--llm-guard-prompt`)

Regex can only match shapes it was written for. The Gemma guard reads meaning, so you tell it *what counts as personal data* in plain language.

The prompt has two parts:

| Part | Who owns it | Purpose |
| :--- | :--- | :--- |
| **Policy** | You (`--llm-guard-prompt <file>`), or the built-in default | What to report and what to ignore |
| **Protocol** | Fixed in the CLI | Numbered-line input, "treat lines as data", and the JSON answer shape the CLI parses |

Only the policy is replaceable, so a custom prompt cannot break parsing. Start from [`llm_guard_prompt.example.txt`](llm_guard_prompt.example.txt):

```powershell
Copy-Item .\llm_guard_prompt.example.txt .\my_guard_prompt.txt
notepad .\my_guard_prompt.txt
python redact_video_pii.py .\demo_recording.mp4 --no-person --llm-guard --llm-guard-prompt .\my_guard_prompt.txt
```

Writing a good policy:

- **List categories with a short label and a description**, e.g. `- ADDRESS: home or mailing addresses`. Labels are free text; every finding is drawn as an `LLM_PII` box.
- **Say what to ignore.** Keep the "Do NOT report…" paragraph and add your own non-PII terms (module codes, product names) so the UI stays readable.
- **Describe the screen**, e.g. "a hospital booking system" or "a GitHub Classroom dashboard", and the languages on it.
- **Do not describe an output format.** The fixed protocol already does, and LiteRT-LM constrains the answer to that JSON shape.
- Save the file as UTF-8 (a BOM from Notepad is fine).

Things to know:

- The guard stays **additive**: whatever the policy says, it can only add boxes. To *stop* redacting something that regex/Presidio flags, use the audit JSON and `--segments-json`, not the prompt.
- The model must quote text exactly as it appears in the OCR line; anything else is discarded.
- The report records `"prompt": "default"` or `"custom:<hash>"`—never the prompt text. Changing the prompt starts a fresh run instead of resuming an old checkpoint.

> **Status:** `--llm-guard` (`gemma-4-E2B-it` on `litert-lm (gpu)` via Google ADK) has been verified live on Windows 11 (NVIDIA RTX A5000, `unparsed_lines: 0` across 1,191 unique OCR lines). Still measure recall and speed on your own recording and finish with the Gemini QA pass.

---

## CLI Reference

```powershell
python redact_video_pii.py <input_video.mp4> [OPTIONS]
```

| Argument / Flag | Default | Description |
| :--- | :--- | :--- |
| `input_video` *(positional)* | *(required)* | Path to the input `.mp4` screen recording. |
| `--output`, `-o` | `<name>_redacted.mp4` | Output video path. |
| `--mode`, `-m` | `box` | Redaction style. Currently supports `box` only (solid dark bar). |
| `--no-sample` / `--sample` | `--no-sample` | Process every frame by default (with static-frame reuse skipping unchanged frames). Pass `--sample` for faster keyframe sampling. |
| `--sample-fps` | `2.0` | Baseline OCR sampling rate in FPS when `--sample` is enabled (`0.1`–`30.0`). |
| `--scene-threshold` | `12.0` | Mean pixel-diff threshold (`1.0`–`100.0`, 0–255 scale) to trigger immediate scene-change OCR when `--sample` is enabled. |
| `--static-mode` | `tile` | Static-frame strategy when `--no-sample` is active: `tile` (`960×540` BGR max-channel `8×6` tile-grid diff + Dirty-ROI partial OCR + retroactive static-run backfill + 1-frame motion gap bridging), `legacy` (`320×180` gray), or `off` (OCR every frame, zero skipping). |
| `--static-refresh-frames` | `120` | Force a fresh full-frame OCR after this many consecutive static-reused frames (`0`–`3600`; `0` disables periodic refresh). |
| `--ocr-engine` | `rapidocr` | OCR backend: `rapidocr` (`PP-OCRv5` ONNX via `rapidocr>=3.0.0`, with automatic fallback to legacy `rapidocr-onnxruntime`) or `tesseract`. |
| `--ocr-model` | `auto` | RapidOCR `PP-OCRv5` model tier: `auto` (`server` on CUDA GPU, `mobile` on CPU / ARM64), `mobile`, or `server`. |
| `--ocr-scale` | `1.0` (`rapidocr`) / `2.0` (`tesseract`) | Upscale factor before OCR (`1.0`–`4.0`). |
| `--gpu` / `--no-gpu` | `--gpu` | Auto-use NVIDIA GPU (CUDA OCR + `h264_nvenc`) when available; pass `--no-gpu` for CPU-only execution. |
| `--workers`, `-w` | `0` *(auto)* | Parallel OCR workers (`0` = auto-uses cached **`optimal_workers`** from `--benchmark`'s worker sweep, clamped `[1, 8]`, or falls back to heuristic caps; manual range `1`–`64`). |
| `--resume` / `--no-resume` | `--resume` | Automatically resume from `<name>_redaction_checkpoint.jsonl` if a matching prior run was interrupted. |
| `--no-person` | `false` | Disable English spaCy NER `PERSON` detection to reduce false positives on UI labels. |
| `--custom-terms` | `None` | Comma-separated blocklist terms or path to a local UTF-8 `.txt` file (one term per line; `#` comments ignored). |
| `--redact-module-codes` | `false` | Also redact VTC/HKIIT module & class codes (e.g., `IT114105`, `SE3102`) as `VTC_MODULE_CODE`. |
| `--padding` | `6` | Pixel padding added to all four sides of detected bounding boxes (`0`–`50`). |
| `--min-score` | `0.4` | Minimum Presidio confidence score (`0.0`–`1.0`). |
| `--box-color` | `#111111` | Hex color for solid redaction bars in `box` mode. |
| `--redact-qr` / `--no-redact-qr` | `--redact-qr` | Detect and redact QR codes using OpenCV `QRCodeDetector` (`detectMulti` with `detect` fallback; enabled by default). |
| `--redact-faces` / `--no-redact-faces` | `--no-redact-faces` | Optional: detect and redact human faces using OpenCV Haar cascade (OFF by default). |
| `--redact-audio` / `--no-redact-audio` | `--no-redact-audio` | Optional: detect and surgically mute or bleep spoken PII using **Google ADK + LiteRT-LM + Gemma 4 E2B native audio** (unified multimodal adapter with 12-turn conversation reuse, zero Whisper needed; OFF by default). Records `audio_redaction` (zero transcript text) and scrubbed `audio.chunk`/`audio.refine` ADK spans under `--trace`. |
| `--audio-redact-mode` | `mute` | Audio PII redaction style when `--redact-audio` is enabled: `mute` (silence) or `bleep` (1 kHz tone). |
| `--mute-audio` | `false` | Optional: strip the **entire** audio track (`-an`) via FFmpeg instead of copying audio (takes precedence over `--redact-audio`; use `--redact-audio` for surgical mute/bleep of spoken PII only). |
| `--preview-frames` | `false` | Save annotated debug PNGs (boxes + entity type/score, no raw text) into `./debug_redactions/`. |
| `--cq` | `20` | Encoder quality (`-cq` for NVENC, `-crf` for libx264; `0`–`51`). Higher is smaller, e.g. `26` to stay under upload limits. |
| `--llm-guard` / `--no-llm-guard` | `--no-llm-guard` | Second-pass PII check of OCR text with a small Gemma model running **in-process** on LiteRT-LM, orchestrated by Google ADK (needs `pip install google-adk litert-lm-api litert-lm` and a one-time model download). Adds `LLM_PII` boxes; never removes detections; no model server or network. |
| `--llm-guard-model` | `gemma-4-E2B-it` | Model ID imported with `litert-lm import`, or a path to a `.litertlm` file. |
| `--llm-guard-prompt` | built-in policy | UTF-8 text file with your own PII policy for the guard (what to report / ignore). The output-format protocol stays fixed. Requires `--llm-guard`. |
| `--trace` | `false` | Export privacy-safe OpenTelemetry spans (including scrubbed Google ADK spans, zero raw PII text, basenames only) to `<output_stem>_redaction_trace.jsonl` and/or `<output_stem>_redaction_trace.perfetto.json`. |
| `--trace-output` | `<output_stem>_redaction_trace.{jsonl,perfetto.json}` | Optional path for the trace file (derives sibling `.jsonl`/`.perfetto.json` when `--trace-format both`; implies `--trace`). |
| `--trace-format` | `both` | Trace output format: `jsonl`, `perfetto` (`ui.perfetto.dev`), or `both`. |
| `--vlm-verify` | `false` | Run 100% offline **Gemma 4 E2B Vision** QA (**Google ADK + LiteRT-LM** unified multimodal adapter with 12-turn conversation reuse, auto GPU/CPU) on the rendered output video; records `vlm_verification` (timestamps & categories only, zero raw PII) and scrubbed `vlm.frame` ADK spans under `--trace`. Works after normal redaction and `--segments-json`. |
| `--vlm-verify-only` | `false` | Standalone Phase 2 verification on an existing redacted video — skips OCR, Presidio, and FFmpeg. Updates `<base>_redaction_report.json` in place when present alongside `*_redacted.mp4`, otherwise writes `<stem>_vlm_verification.json`. |
| `--vlm-verify-mode` | `keyframes` | Frame selection for `--vlm-verify` / `--vlm-verify-only`: `keyframes` (scene changes), `sample` (at `--vlm-verify-fps`), `non-static` (all changed frames), or `all` (every frame). |
| `--vlm-verify-fps` | `1.0` | Sampling rate in FPS when `--vlm-verify-mode sample` is used (`0.1`–`30.0`). |
| `--benchmark` | `false` | Per-machine **cached** + instant 3-frame seek (`15%`, `50%`, `85%`) benchmark — zero full-video scan, zero raw PII logged. Sweeps parallel OCR worker counts (`1, 2, 4, ...`, stopping when throughput plateaus) to print **`Opt. Workers`** and real multi-worker **`Eff. ms/frame`**, caches results locally by GPU/CPU + resolution bucket (`hardware_benchmark.json`, zero video paths/PII stored, auto-used by `--workers 0`), and exits `0` without writing `_redacted.mp4` or `_redaction_report.json`. Repeat runs print instant `< 0.2s` lookup ETAs from header metadata alone (OCR: `1.0 FPS`, `2.0 FPS`, `All frames`; `llm-guard`: init time, `ms/batch`, `ms/unique line`, unique-line ETAs; `audio`: init time, `ms / 3s chunk`, real-time factor, speech ETAs; `parallel`: OCR || Audio speedup; plus the estimated duration to run `--scan-static`). |
| `--scan-static` | `false` | With `--benchmark`: run one decode-only OpenCV pass (zero OCR/AI) to compute exact `static`, `dirty-ROI` (with avg area %), `full-frame OCR`, `VLM keyframes`, and `non-static` counts & ETAs (`Tile mode (exact)` column for OCR; exact `keyframes` & `non-static` rows for VLM). |
| `--parallel-audio` / `--no-parallel-audio` | `--parallel-audio` | Run OCR/Guard and Native Audio PII concurrently via ADK `ParallelAgent` when `--redact-audio` is active (auto-falls back to sequential if the cached `parallel` probe marks it unsupported). |
| `--self-heal` / `--no-self-heal` | `--no-self-heal` | Opt-in ADK `LoopAgent`: run targeted `2.0×` high-sensitivity re-OCR (`min_conf=15`, `min_score=0.25`) + adjacent-frame check on flagged VLM frames, patch `_redaction_report.json`, fast re-render via `--segments-json`, and re-verify only those frames. |
| `--self-heal-max-iters` | `2` | Maximum iterations for the `--self-heal` ADK `LoopAgent` (`1`–`5`). |
| `--benchmark-models` | `v5-mobile,v5-server,tesseract,llm-guard,audio` *(+ auto `parallel`)* | Comma-separated candidates for `--benchmark`: `v5-mobile`, `v5-server`, `tesseract`, `llm-guard`, `audio`, `vlm`, `parallel` (auto-runs `parallel` when both OCR and `audio` succeed in default Phase 1 benchmark; pass `"vlm"` in Phase 2 on `<name>_redacted.mp4`). |
| `--refresh-benchmark` | `false` | Ignore the cached per-machine hardware benchmark timings (`hardware_benchmark.json`) and re-measure from scratch. |
| `--segments-json` | `None` | Skip OCR/Presidio entirely and render directly from a masking JSON file (either a full report dict with `"segments"` or a JSON list of segment objects). |

### Practical PowerShell Examples

**Default full-frame redaction (RapidOCR + static-frame reuse + auto GPU/NVENC + checkpoint/resume):**
```powershell
python redact_video_pii.py .\lecture_recording.mp4
```

**Reduce UI false positives with `--no-person` and save debug preview PNGs:**
```powershell
python redact_video_pii.py .\portal_walkthrough.mp4 `
  --no-person `
  --preview-frames `
  --output .\portal_walkthrough_safe.mp4
```

**Custom PII blocklist file (`.txt`, one term per line) with custom bar color and padding:**
```powershell
python redact_video_pii.py .\screen_capture.mp4 `
  --custom-terms .\pii_blocklist.txt `
  --padding 8 `
  --box-color "#000000"
```

**Force CPU-only execution or switch to Tesseract (`eng` + `chi_tra`):**
```powershell
# RapidOCR on CPU
python redact_video_pii.py .\lecture_recording.mp4 --no-gpu

# Tesseract fallback
python redact_video_pii.py .\lecture_recording.mp4 --ocr-engine tesseract
```

**Fast keyframe sampling (less strict—may briefly miss PII during rapid transitions):**
```powershell
python redact_video_pii.py .\lecture_recording.mp4 --sample --sample-fps 4.0 --scene-threshold 10.0
```

**Phase 1 — Instant cached benchmark + optional 1-pass exact static-frame scan (touches no output files):**
```powershell
python redact_video_pii.py .\lecture_recording.mp4 --benchmark
# Optional decode-only pass (zero AI/OCR) for exact static/dirty-ROI/full-frame counts & Tile-mode ETAs:
python redact_video_pii.py .\lecture_recording.mp4 --benchmark --scan-static
# Pass --refresh-benchmark to ignore the local per-machine cache and re-measure:
python redact_video_pii.py .\lecture_recording.mp4 --benchmark --refresh-benchmark
```

**Phase 2 — Instant VLM benchmark (optional `--scan-static`) & standalone offline Gemma 4 Vision QA:**
```powershell
python redact_video_pii.py .\lecture_recording_redacted.mp4 --benchmark --benchmark-models "vlm"
python redact_video_pii.py .\lecture_recording_redacted.mp4 --benchmark --benchmark-models "vlm" --scan-static
python redact_video_pii.py .\lecture_recording_redacted.mp4 --vlm-verify-only --vlm-verify-mode keyframes
```

**Zero-OCR fast re-render after editing the audit JSON:**
```powershell
python redact_video_pii.py .\lecture_recording.mp4 `
  --segments-json .\lecture_recording_redaction_report.json `
  --output .\lecture_recording_final.mp4
```

### Supported Entities

- **Built-in Presidio:** `PERSON` *(disabled with `--no-person`)*, `EMAIL_ADDRESS`, `PHONE_NUMBER`, `URL`, `CREDIT_CARD` *(Luhn-validated)*, `IBAN_CODE` *(Mod-97-validated)*, `IP_ADDRESS` *(filters out loopback/unspecified `127.0.0.1`, `0.0.0.0`, `::1`)*
- **OCR-tolerant add-ons (reported as the standard types):** emails with OCR-inserted spaces/commas (`name @ domain.hk`), full-width characters (`＠`, `．`) or `@` misread as `O`/`Q`/`©`; `localhost` / IPv4 URLs with ports; scheme URLs without a TLD (`http://intranet/page`); Hong Kong phone numbers (`+852 9123 4567`, or `9123 4567` near "phone"/"tel")
- **High-precision ID, secret, date & address recognizers:**
  - `HKID` — Hong Kong Identity Card numbers validated with the exact **Mod-11 check digit**
  - `US_SSN` — US Social Security Numbers (excludes `000`/`666`/`9xx`, `00`, `0000`)
  - `GOV_ID` — Label-gated Passport, Driver's License, and National ID numbers (English & Traditional Chinese labels)
  - `SECRET_KEY` — Developer secrets and tokens (Google API `A[Il1]za...`, AWS `AKIA`/`ASIA`, GitHub `ghp_`/`github_pat_`, `sk-` keys, Slack `xox...`, JWTs, Bearer tokens, and `.env` assignments)
  - `DATE_OF_BIRTH` — Strictly label-gated (`DOB:`, `Date of Birth:`, `Born:`, `出生日期`) so ordinary UI timestamps like `Tue 12/22/2026 2:33 PM` are never redacted
  - `STREET_ADDRESS` — Label-gated residential/mailing addresses or structured numbered street names
- **OpenCV visual detectors:**
  - `QR_CODE` — **ON by default** (`--redact-qr` / `--no-redact-qr`), detects QR codes via `cv2.QRCodeDetector`
  - `FACE` — **OFF by default** (`--redact-faces` / `--no-redact-faces`), optional Haar cascade webcam/face redaction using local CLAHE contrast enhancement
- **Custom HK / VTC recognizers:**
  - `VTC_STUDENT_ID` — 9-digit student IDs starting with `2` (also inside URLs/usernames such as `id_212345678`, or with `0`/`1` misread as `O`/`l`), or masked `XXddddddX`
  - `HK_ROMANIZED_NAME` — Cantonese / Mandarin Romanized names, matched case-sensitively: `CHAN Tai Man`, `CHAN TAI MAN`, `CHAN, Tai-man`, `Tai Man CHAN`, `Chan Tai Man`, plus OCR-glued forms such as `WONGSiuMing` or `LEE KaYan` (lowercase prose and `Hong Kong` are ignored)
  - `ZH_PERSON` — 2–4 character Traditional Chinese names with surname, label, or table-context heuristics (filtering common UI stopwords)
  - `VTC_MODULE_CODE` — Optional (`--redact-module-codes`), matches module/class codes
  - `CUSTOM_TERM` — Case-insensitive terms supplied via `--custom-terms`
  - `LLM_PII` — Optional (`--llm-guard`), extra names/usernames/IDs found by the in-process Gemma guard (Google ADK + LiteRT-LM). One-time setup: `pip install google-adk litert-lm-api litert-lm`, then `litert-lm import --from-huggingface-repo litert-community/gemma-4-E2B-it-litert-lm gemma-4-E2B-it.litertlm gemma-4-E2B-it`

> No local detector is perfect (OCR can miss text entirely, e.g. a row clipped at the frame edge). Always finish with the Gemini review of the redacted video described in the Agent Skill workflow below.

---

## Using with Google Antigravity & Gemini

This repository ships with a workspace Agent Skill at [`.agents/skills/video-pii-redactor/SKILL.md`](.agents/skills/video-pii-redactor/SKILL.md). When you ask Google Antigravity to redact PII from a local `.mp4` screen recording, the skill orchestrates a four-stage workflow:

1. **Automated Pre-Flight Checks:** Verifies `.venv`, `requirements.txt`, an offline spaCy model, the optional LiteRT-LM Gemma model for `--llm-guard`, FFmpeg, NVIDIA GPU / CUDA version (choosing the matching `onnxruntime-gpu` package or keeping CPU `onnxruntime`), and Tesseract language packs if selected.
2. **Interactive Method Selection & Strict PII Scope:** Prompts you to choose between full-frame automated + review (recommended), full-frame automated only, or fast sampling, while enforcing strict PII boundaries (redacting names, student IDs, emails, phone numbers, and personal usernames—never course codes, institution names, UI labels, or terminal output).
3. **Local Offline Execution & Audit JSON Inspection:** Runs `redact_video_pii.py` locally with checkpoint/resume enabled and inspects `<name>_redaction_report.json` (zero raw PII text) to summarize `entity_summary`, `total_redaction_segments`, and the encoder used—spotting noise such as `URL`-only false positives.
4. **Gemini Multimodal Review & Fast Re-Render Loop (required last step):** Inspects `<name>_redacted.mp4` directly with `read_file` (**Gemini** multimodal video verification), edits `<name>_redaction_report.json` (or `<name>_masks.json`) to drop false positives and add any missed boxes, and re-renders via `--segments-json` without re-running OCR/Presidio.

---

## Real-World Benchmark (Anonymized)

Measured locally on an anonymized 1080p60 bilingual portal screen recording:

| Metric | Value |
| :--- | :--- |
| **Input video** | `1920×1080` @ `60 fps`, `623.42s` (~10m 23s), `37,405` total frames |
| **Hardware & config** | NVIDIA RTX A5000 · `--ocr-engine rapidocr` (CUDA) · `h264_nvenc` · `--no-person` |
| **Static-frame reuse** | Skipped **33,936 / 37,405** frames (**90.7%**); ran OCR on 3,469 unique frames |
| **Interval merging** | **327,756** raw detections → **618** continuous redaction segments |
| **Total runtime** | **20m 16s** (`18m 30s` OCR + Presidio · `1m 35s` NVENC render) |

### Dynamic VRAM Auto-Adjustment & VRAM-Aware Benchmarking

- **VRAM-Aware `--benchmark` (`ocr_sweep_version = 3`):** GPU OCR worker sweeps stop cleanly at **`<= 75%` VRAM** to prevent paging cliffs, measure per-worker OCR VRAM alongside Gemma 4 VRAM, and report both **`OCR only`** and co-resident **`OCR + --llm-guard`** worker budgets (automatically applied by `--workers 0`).
- **Dynamic Runtime GPU Session Pool (`_ManagedRapidOcrPool`):** On CUDA GPUs, auto-workers dynamically calibrate startup capacity against an **`<= 80%` VRAM ceiling** and poll live VRAM during execution—evicting excess idle and checked-out ONNX Runtime CUDA sessions if usage hits **`>= 88%`** (emitting live `vram_scale` progress events in `adk web`).
- **Two-Stage Deferred Bulk-Batched `LlmPiiGuard`:** When `--llm-guard` is enabled, **Stage 1a** runs OCR + Presidio non-stop at full GPU worker speed (zero per-frame LLM stalls, zero OCR/Gemma VRAM overlap) and closes the GPU OCR pool before **Stage 1b** lazily loads Gemma 4 Text Guard to scan all deduplicated unique OCR lines in packed 16-line batches (streaming live `llm_guard` batch progress events in `adk web`).

---

## Outputs & Privacy-Safe Audit Schema

- **`<name>_redacted.mp4`** *(or `--output`)* — Encoded with `h264_nvenc` (`-preset p4 -cq 20`) or `libx264` (`-preset medium -crf 20`; change either with `--cq`), `yuv420p`, `-movflags +faststart`, copied audio (`-c:a copy`), and source container metadata/chapters stripped.
- **`<name>_redaction_report.json`** *(saved alongside the input video)* — Privacy-safe JSON audit log recording metadata, counts, timestamps, entity types, and bounding boxes. When `--llm-guard` is used, it includes `llm_guard` stats; when `--redact-audio` is enabled, it includes `audio_redaction` (`model`, `runtime`, `mode`, `chunks_checked`, `total_audio_sec`, and `flagged_segments` timestamps + `categories` only — **zero raw transcript text**); when `--vlm-verify` or `--vlm-verify-only` is enabled, it includes `vlm_verification` (`model`, `runtime`, `mode`, `sample_fps`, `frames_checked`, `total_frames`, `passed`, and `flagged_frames` with `frame_idx`, `timestamp_sec`, and `categories` only — if no `*_redaction_report.json` exists alongside `*_redacted.mp4`, `--vlm-verify-only` writes `<stem>_vlm_verification.json`). **Raw PII text is never written to the report.**
- **`<name>_redaction_checkpoint.jsonl`** *(saved alongside the output video during execution)* — Incremental per-frame checkpoint enabling automatic `--resume` if interrupted; removed automatically once the final report is written.
- **`<name>_redaction_trace.jsonl`** *(when `--trace` or `--trace-output` is passed with `--trace-format jsonl` or `both`)* — Privacy-safe local OpenTelemetry JSONL trace recording pipeline stage timings and scrubbed Google ADK spans (raw PII text stripped, basenames only; defaults to `<output_stem>_redaction_trace.jsonl`).
- **`<name>_redaction_trace.perfetto.json`** *(when `--trace` or `--trace-output` is passed with `--trace-format perfetto` or `both`)* — Chrome Trace Event JSON with 3 named swimlanes (`01 Pipeline Stages`, `02 OCR & Presidio`, `03 Gemma 4 / Google ADK`) ready for drag-and-drop into [`https://ui.perfetto.dev`](https://ui.perfetto.dev) (100% client-side in your browser, zero raw PII; defaults to `<output_stem>_redaction_trace.perfetto.json`).
- **`./debug_redactions/`** *(only when `--preview-frames` is passed)* — Annotated PNGs (`frame_000123_t2.05s.png`) showing bounding boxes, entity types, and confidence scores.

### Audit Report Schema Example

```json
{
  "generated_at_utc": "2026-01-15T10:30:00.123456+00:00",
  "mode": "box",
  "encoder": "h264_nvenc",
  "ocr_languages": "ch+en",
  "padding_px": 6,
  "sample_fps": 2.0,
  "scene_threshold": 12.0,
  "video": {
    "input_file": ".\\lecture_recording.mp4",
    "output_file": ".\\lecture_recording_redacted.mp4",
    "width": 1920,
    "height": 1080,
    "fps": 60.0,
    "duration_sec": 623.42,
    "total_frames": 37405,
    "sampled_frames": 37405
  },
  "entity_summary": {
    "EMAIL_ADDRESS": 46062,
    "HK_ROMANIZED_NAME": 20518,
    "PHONE_NUMBER": 40,
    "URL": 261021,
    "VTC_STUDENT_ID": 115
  },
  "total_redaction_segments": 618,
  "segments": [
    {
      "x": 140,
      "y": 212,
      "w": 188,
      "h": 28,
      "t_start": 12.5,
      "t_end": 48.25,
      "entity_types": ["HK_ROMANIZED_NAME"]
    }
  ]
}
```

### Testing

Run the recognizer, hardening, and zero-mock end-to-end sample-image test suite locally with:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

- `tests/test_recognizers_and_hardening.py` — Unit & regression tests for regex boundaries, explicit `global_regex_flags`, HKID Mod-11 validation, `SECRET_KEY`, loopback IP filtering, static-frame refresh, tracing scrubber, `--benchmark`, and `--vlm-verify`.
- `tests/test_sample_image_redaction.py` — Real end-to-end tests (`57` tests total across the suite, actual `RapidOCR` `v5-mobile` + Presidio + `cv2.QRCodeDetector` + Haar cascade + FFmpeg render, zero mocks) covering a synthetic `1600×1100` dashboard (all 16 always-on PII categories, 6 negative controls, pure-Python ISO Version-1 QR code, and fictional `tests/fixtures/sample_face.png`) plus a `1600×1000` dark-mode VS Code `.env.local` / terminal secrets fixture (`AIza`, `AKIA`, `ghp_`, `github_pat_`, `sk-proj-`, `xoxb-`, JWT, `Bearer`, `DB_PASSWORD`, non-loopback IPv4, and negative controls).
- `tests/test_sample_audio_redaction.py` — Unit tests for RMS VAD chunking and FFmpeg mute/bleep filtergraphs, plus a real end-to-end synthetic-audio test (Windows `System.Speech` TTS 2-phrase WAV muxed to `.mp4` → actual `litert-lm` + `gemma-4-E2B-it` native audio PII detection → real FFmpeg `mute` & 1 kHz `bleep` verification, zero mocks).
- `tests/test_static_frame_enhancements.py` — Zero-mock tests for `960×540` BGR `8×6` tile-grid diff (small 12px email & compact 3-char Chinese name), real `RapidOCR` `v5-mobile` Dirty-ROI partial OCR on a 3-frame `1280×720` video with shifting face + new `HKID`, retroactive static-run backfill, 1-frame motion gap bridging, and `StaticMode.OFF`.
- `tests/test_adk_workflow_and_eval.py` — Tests for shared ADK `before_model_callback` / `after_model_callback`, cached `parallel` OCR || Audio probe, `adk_redactor.agent.root_agent` `SequentialAgent` / `ParallelAgent` / `LoopAgent` workflow & self-healing loop, real zero-mock `hooks=None` end-to-end live-streaming `root_agent` execution (`adk web` mode) + per-frame VLM / per-chunk audio streaming, and schema validation of the reproducible zero-PII ADK EvalSet at `evals/pii_guard.evalset.json` (loadable by `google.adk.evaluation.eval_set.EvalSet`).
