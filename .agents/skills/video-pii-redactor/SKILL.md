---
name: video-pii-redactor
description: >-
  Redacts Personally Identifiable Information (PII) from local .mp4 screen recordings
  100% offline using OpenCV frame streaming/sampling, RapidOCR v3+ (PP-OCRv5 ONNX,
  unified Traditional/Simplified Chinese + English, cross-platform CPU or CUDA GPU with
  legacy rapidocr-onnxruntime fallback) or Tesseract OCR (eng + chi_tra), Microsoft
  Presidio (built-in + OCR-tolerant email/URL/phone patterns and Hong Kong/VTC student
  ID, Romanized name, and Chinese name recognizers), optional in-process Gemma 4 E2B
  text guard (Google ADK + LiteRT-LM), native audio PII muting/bleeping (--redact-audio),
  and local Vision verification (--vlm-verify), plus FFmpeg (h264_nvenc with libx264
  fallback). Use when the user asks to redact or mask PII, student IDs, names, emails,
  spoken PII, or sensitive portal info in an .mp4 video.
---

# Video PII Redactor Skill

This skill guides you through running [redact_video_pii.py](../../../redact_video_pii.py) to detect and redact PII in `.mp4` screen captures 100% locally offline.

## Pre-Flight Checks & Dependency Installation

Before running redaction, verify and ensure every required dependency is installed:

1. **Python Virtual Environment & Packages**:
   - Check if `.venv\Scripts\python.exe` exists; if not, create it (Python 3.10–3.12 recommended; **3.11 or 3.12 is required** if the user wants `--llm-guard`):
     ```powershell
     python -m venv .venv
     .\.venv\Scripts\python.exe -m pip install -r requirements.txt
     ```
   - Verify a local spaCy English model (`en_core_web_sm`, `en_core_web_md`, or `en_core_web_lg`) is installed; if missing, install it once so runtime stays 100% offline:
     ```powershell
     .\.venv\Scripts\python.exe -c "import spacy.util; assert any(spacy.util.is_package(m) for m in ('en_core_web_lg','en_core_web_md','en_core_web_sm'))"
     # If the check fails:
     .\.venv\Scripts\python.exe -m spacy download en_core_web_sm
     ```

2. **FFmpeg (with NVENC or libx264)**:
   - Verify `ffmpeg` is available in `PATH`:
     ```powershell
     ffmpeg -version | Select-Object -First 1
     ```
   - If missing, install it (e.g., `winget install Gyan.FFmpeg`) and refresh `PATH`.

3. **OCR Engine (`rapidocr` default, or `tesseract` fallback)**:
   - `rapidocr>=3.0.0` (`PP-OCRv5`, unified Traditional/Simplified Chinese + English) and explicit `onnxruntime>=1.19.0` are included in `requirements.txt` and work out of the box on **CPU** across Windows, macOS, and Linux (x64 & ARM64). If `rapidocr` v3 is absent, the script automatically falls back to legacy `rapidocr-onnxruntime` (`PP-OCRv4`).
   - **`Global.use_cls = False`** is set automatically for upright desktop screen captures (~15% faster, no unused `cls` orientation model downloaded or loaded).
   - On first run, `rapidocr` v3 performs a one-time download of the `PP-OCRv5` ONNX weights (~20 MB for `mobile`, ~165 MB for `server` — cached locally) so all subsequent runs stay 100% offline.

   | Option | Flags | Weights (ONNX) | Fit |
   | :--- | :--- | :--- | :--- |
   | **`PP-OCRv5 server`** | `--ocr-engine rapidocr --ocr-model server` *(default on CUDA GPU via `auto`)* | ~165 MB (`det 84 MB + rec 81 MB`) | Unified 繁/簡中 + EN, highest dense-UI/table accuracy (recommended when CUDA GPU is available) |
   | **`PP-OCRv5 mobile`** | `--ocr-engine rapidocr --ocr-model mobile` *(default on CPU-only desktops via `auto`)* | ~20 MB (`det 4.6 MB + rec 15.9 MB`) | Unified 繁/簡中 + EN, fast lightweight tier (faster than legacy PP-OCRv4; ideal on CPU/macOS/ARM64) |
   | **`Tesseract OCR`** | `--ocr-engine tesseract` (`eng + chi_tra`, `2.0×` upscale) | System `tessdata` | CPU fallback when ONNX Runtime is unavailable |

   *(Exact `ms/frame` depends on your machine — use `--benchmark` in Procedure Step 1 to measure real local timings before committing to a full run.)*
   - **Optional NVIDIA GPU acceleration**: First check whether an NVIDIA GPU and CUDA Toolkit are installed (`nvidia-smi` and `nvcc --version`). Based on the detected CUDA version:
     - **CUDA 12.x** (e.g., `12.6`):
       ```powershell
       .\.venv\Scripts\python.exe -m pip uninstall -y onnxruntime
       .\.venv\Scripts\python.exe -m pip install "onnxruntime-gpu==1.22.0" nvidia-cudnn-cu12
       ```
     - **CUDA 13.x**:
       ```powershell
       .\.venv\Scripts\python.exe -m pip uninstall -y onnxruntime
       .\.venv\Scripts\python.exe -m pip install onnxruntime-gpu
       ```
     - **No NVIDIA GPU / no CUDA**: Keep the default CPU `onnxruntime` from `requirements.txt` (do not install `onnxruntime-gpu`).
     The script automatically probes CUDA and falls back to CPU if no GPU is present (or pass `--no-gpu` to force CPU).
   - If using `--ocr-engine tesseract`, check installed Tesseract languages:
     ```powershell
     tesseract --list-langs
     ```
     Ensure **both** `eng` and `chi_tra` are listed. If `tesseract` is missing, install it (`winget install UB-Mannheim.TesseractOCR`). If `chi_tra` is missing, download `chi_tra.traineddata` from `https://github.com/tesseract-ocr/tessdata_fast/raw/main/chi_tra.traineddata` into `C:\Program Files\Tesseract-OCR\tessdata\chi_tra.traineddata` (or a local folder via `TESSDATA_PREFIX`).

4. **Optional In-Process Gemma Guard (`--llm-guard`, Google ADK + LiteRT-LM)**:
   Only needed when the user asks for the extra LLM guard. The model runs inside the CLI process on LiteRT-LM (Google AI Edge); there is no model server and nothing leaves the machine.
   - Confirm the venv uses Python 3.11 or 3.12 (`.\.venv\Scripts\python.exe --version`). `google-adk` and `litert-lm-api` do not install on 3.10.
   - Install the runtime (prebuilt wheels exist for Windows x64 and ARM64) and import the model once (about 2.6 GB; this is the only step that uses the network):
     ```powershell
     .\.venv\Scripts\python.exe -m pip install google-adk litert-lm-api litert-lm
     .\.venv\Scripts\litert-lm.exe import --from-huggingface-repo litert-community/gemma-4-E2B-it-litert-lm gemma-4-E2B-it.litertlm gemma-4-E2B-it
     ```
     If Hugging Face asks for authentication, set `$env:HF_TOKEN` first or pass `--huggingface-token`.
   - Verify the model is in place (default location `%USERPROFILE%\.litert-lm\models\gemma-4-E2B-it\model.litertlm`, or under `$env:LITERT_LM_DIR` if set):
     ```powershell
     .\.venv\Scripts\litert-lm.exe list
     Test-Path "$env:USERPROFILE\.litert-lm\models\gemma-4-E2B-it\model.litertlm"
     ```
   - Do not ask the user to choose a backend. The CLI uses the GPU automatically when an NVIDIA GPU is detected, tests it with one tiny generation, and falls back to CPU on any failure (`--no-gpu` forces CPU). Report the backend shown on the `LLM Guard:` line.
   - If the model is missing or the packages are not installed, the CLI stops with the exact command to run. Never point the guard at a remote or hosted model.

## Procedure

> **Strict PII Scope:** Only redact actual PII — **person/student names** (English, Romanized, Chinese), **student IDs**, **government IDs** (HKID w/ Mod-11, US SSN, Passport/Driver's License/National ID), **emails**, **phone numbers**, **credit cards / IBANs**, **API keys / secrets / tokens**, **non-loopback IP addresses**, **dates of birth** (label-gated), **street addresses**, **personal usernames**, **QR codes** (ON by default), and optional **faces**, **surgical voice PII muting/bleeping** (`--redact-audio`, powered by Google ADK + LiteRT-LM + Gemma 4 E2B native audio via the unified multimodal adapter — zero Whisper needed, emits scrubbed `audio.chunk`/`audio.refine` ADK spans under `--trace`), or **full audio stripping** (`--mute-audio`). **Never** redact non-PII such as course/module codes (e.g., `IT114105`, `ITE3101`), class codes, institution names (`HKIIT`, `VTC`), UI dates/timestamps (e.g., `Tue 12/22/2026 2:33 PM`), loopback `127.0.0.1`, generic URLs, UI labels, or normal code/terminal output.

Always follow this **Two-Phase Fresh-Start Workflow**: never assume prior run data, and never ask for VLM verification sampling before `<name>_redacted.mp4` exists.

> **Strict Benchmark-Before-Pick Rule:** Every selectable model offered in Phase 1 Step 2 / Step 2b and Phase 2 Step 5 MUST have succeeded in its automatic Pre-Step — in **both** Default Mode and Custom Mode, **never auto-select or offer failed or missing models**. Phase 1 Step 1 runs automatically with zero user prompt (skip only if the user already supplied exact CLI flags and asked to run immediately).

> **Always Show Estimated Time on Every Question (Computed, Never Guessed):** Every `ask_question` option across both Phase 1 and Phase 2 MUST display a concrete estimated duration computed **strictly from measured benchmark timings or exact sampling/header math** (`frames × ms/frame`, `chunks × ms/chunk`, `batches × ms/batch`) — **never hardcoded guesses or invented ranges**:
> - **Phase 1 Step 2 (Default vs Custom Mode Picker):** Show the exact auto-selected Default Mode preset and its computed ETAs from Step 1 (`Tile mode (exact)`, `--llm-guard`, `--redact-audio` / overlapped `ADK ParallelAgent`) directly in the `Default Mode` option label.
> - **Phase 1 Step 2b (Custom Mode Settings):** Show exact computed ETAs on every OCR model, sampling mode, `--llm-guard`, `--redact-audio`, and `--parallel-audio` option.
> - **Phase 2 Step 5 & Step 6 (Custom Mode Verifier & VLM Sampling):** Show exact computed ETAs from Step 4 (`keyframes (exact)`, `non-static (exact)`, `0.5 / 1.0 / 2.0 FPS`, `All frames`).

> **Continuous Progression Rule (NEVER Stop Between Steps):** Never end a turn with a text-only summary whenever another step or `ask_question` follows in the active workflow. Always chain every transition **in the exact same turn**:
> - Step 1 (Automatic Pre-Step: `--benchmark --scan-static`) finishes -> present summary AND **immediately call `ask_question` for Step 2 (Default vs Custom Mode)** in the same turn.
> - Step 2 returns **Default Mode** -> skip Step 2b and **immediately run Step 3** in the same turn; when Step 3 finishes, **immediately run Step 4** (Automatic VLM Pre-Step) and **automatically run Step 6 (`--vlm-verify-only --vlm-verify-mode keyframes`)** without any further prompts (if `vlm` succeeded in Step 4).
> - Step 2 returns **Custom Mode** -> **immediately call `ask_question` for Step 2b** in the same turn; when Step 3 finishes, **immediately run Step 4** and **immediately call `ask_question` for Step 5** in the same turn; if Step 5 returns `Local Gemma 4 Vision` or `Both`, **immediately call `ask_question` for Step 6** in the same turn.
> - Only end a turn without `ask_question` when: (a) a background run was just started and you are handing the live `adk web` link while waiting for completion, (b) the user chose `Done (Automated Only)` in Step 5, or (c) final verification and any requested refinement in Step 6/Step 7 has completed.

### Phase 1 — Automatic Pre-Step & Redaction (on `<input_video.mp4>`)

1. **Automatic Pre-Step: Hardware Benchmark + 1-Pass Static-Frame Scan (No User Prompt)**:
   Run automatically without asking the user (skip only if the user already specified exact CLI flags and asked to run immediately):
   ```powershell
   python redact_video_pii.py "<input_video.mp4>" --benchmark --scan-static
   ```
   - Uses the **per-machine hardware benchmark cache** (`< 0.2s` lookup on hit, zero PII or video paths stored; 3-frame / 3-chunk seek on miss across all 5 Phase 1 models: `v5-mobile`, `v5-server`, `tesseract`, `llm-guard`, `audio`, plus the `parallel` OCR || Audio probe, gracefully skipping any optional model not installed; GPU worker sweeps capped at **`<= 75%` VRAM**, `ocr_sweep_version = 3`; pass `--refresh-benchmark` to re-measure).
   - Runs **one decode-only GPU NVDEC (or SIMD CPU) static/motion pass** (`zero OCR/AI`) to compute exact `static` / `dirty-ROI` (with avg area %) / `full-frame OCR` counts and **`Tile mode (exact)`** ETAs.
   - Does not create or modify `<name>_redacted.mp4` or `<name>_redaction_report.json`.
   - Present the measured OCR table (`Opt. Workers`, `Eff. ms/frame`, `Tile mode (exact)`, `1.0 FPS`, `2.0 FPS`, `All frames`), Gemma 4 Text Guard table (`init time`, `ms/batch`, `ms/unique line`, `50 / 150 / 500 / 1,000` unique-line ETAs), Gemma 4 Audio PII table (`init time`, `ms / 3s chunk`, real-time speed factor, `~70% speech est.`, `100% continuous speech` ETAs), **`Co-Resident VRAM Budget (OCR + --llm-guard)`**, and **`Parallel Execution (ADK ParallelAgent: OCR || Gemma 4 Audio)`** result (`SUPPORTED` + measured `seq -> par` speedup factor, or `NOT RECOMMENDED — using sequential`). Immediately call `ask_question` for Step 2 (Default vs Custom Mode) in the same turn.

2. **Ask User: Default Mode (One-Click Autopilot) vs Custom Mode** *(First user question — ONLY question in Default Mode)*:
   Use `ask_question` with two clear options:
   - **`(Recommended) Default Mode — Auto-run Phase 1 & Phase 2 with recommended settings (zero more prompts)`**:
     - Auto-selects strictly from models that succeeded in Step 1:
       - **Execution Interface:** **Google ADK Web UI (`adk web`)** *(auto-launched one-click live session link)*
       - **OCR Model:** **Fastest succeeded unified CJK+EN `PP-OCRv5` model** (`PP-OCRv5 mobile` when GPU/CPU succeeded; `PP-OCRv5 server` if `mobile` unavailable; `tesseract` only if RapidOCR unavailable) with `--workers 0` *(auto `Opt. Workers` + dynamic `<= 80%` VRAM ceiling)*
       - **Sampling:** `--no-sample --static-mode tile`
       - **Redaction Flags:** `--llm-guard` *(if `llm-guard` succeeded in Step 1)*, `--redact-audio` *(if `audio` succeeded in Step 1)*, plus `--parallel-audio` *(if `parallel` probe reported `SUPPORTED`, else `--no-parallel-audio`)*
       - **Phase 2 Verification:** Automatic offline **Local Gemma 4 Vision (`--vlm-verify-only --vlm-verify-mode keyframes`)** if `vlm` succeeds in Step 4 *(otherwise skips visual QA cleanly)*
     - Embed the concrete auto-selected preset and exact Step 1 computed ETAs (`Tile mode (exact)`, `--llm-guard`, `--redact-audio` / overlapped `ADK ParallelAgent`) right inside this choice label.
     - If selected: **skip Step 2b and immediately run Step 3 in the same turn.**
   - **`Custom Mode — Pick execution interface, OCR model, sampling, flags & verifier step by step`**:
     - If selected: **immediately call `ask_question` for Step 2b in the same turn.**

2b. **Ask User to Pick Custom Redaction Settings** *(Custom Mode ONLY — skipped in Default Mode; **No-Benchmark-No-Pick Rule**)*:
    Use `ask_question` to confirm:
    - **Execution Interface:**
      - **Run in CLI terminal** *(standard headless execution with Rich progress banners)*
      - **Run in Google ADK Web UI (`adk web`)** *(live browser streaming of every frame batch, audio chunk, FFmpeg milestone, and VLM frame at `http://127.0.0.1:8000`)*
    - **OCR Model:** Offer **ONLY** the OCR models that succeeded in Step 1's automatic Pre-Step, each labeled with its benchmarked **`optimal_workers`** (`--workers N`, auto-used by `--workers 0`), real multi-worker **`Eff. ms/frame`**, and exact ETAs (`Tile mode (exact)`, `1.0 FPS`, `2.0 FPS`, `All frames`). Do **NOT** list failed or missing OCR models as selectable choices.
    - **OCR Sampling:** `--no-sample` *(all non-static frames, recommended — show `Tile mode (exact)` ETA)* vs `--sample --sample-fps <rate>` *(faster keyframe sampling; risks brief leaks during rapid transitions)*.
    - **Redaction Flags (multi-select):**
      - `--llm-guard`: Offer **ONLY** if `llm-guard` succeeded in Step 1 (include its measured init time, `ms/batch`, `ms/unique line`, and unique-line ETAs; adds `LLM_PII` boxes, never removes detections; optional `--llm-guard-model` and `--llm-guard-prompt`). Runs as a **two-stage deferred bulk pass**: **Stage 1a** runs OCR + Presidio non-stop at full GPU worker speed (no per-frame LLM stalls, no OCR/Gemma VRAM overlap), closes the GPU OCR pool (releasing 100% of OCR VRAM), and **Stage 1b** loads Gemma 4 Text Guard lazily to scan all deduplicated unique OCR lines in packed 16-line batches (streaming live `llm_guard` batch events in `adk web`). **If `llm-guard` failed or was missing in Step 1, omit `--llm-guard` from Step 2b's options.**
      - `--redact-audio` (`--audio-redact-mode mute|bleep`): Offer **ONLY** if `audio` succeeded in Step 1 (include its measured init time, `ms / 3s chunk`, real-time factor, and speech ETAs; surgically mutes or 1 kHz-bleeps spoken PII using LiteRT-LM + Gemma 4 E2B native audio). **If `audio` failed or was missing in Step 1, omit `--redact-audio` from Step 2b's options.**
      - `--parallel-audio` / `--no-parallel-audio`: **Benchmark-Driven Parallel Recommendations** (carry **both** Step 1 parallel findings into Step 2b):
        - **Intra-stage (`--workers`):** `--workers 0` automatically applies the full `OCR only` GPU worker budget (since deferred `--llm-guard` loads strictly after OCR closes, freeing 100% of OCR VRAM; co-resident budgets remain reported by `--benchmark` for preloaded usage), dynamically calibrates GPU OCR sessions at startup (**`<= 80%` VRAM ceiling**), and evicts excess GPU ONNX sessions mid-run if live VRAM crosses **`88%`** (emitting live `vram_scale` events in `adk web`). Display each OCR model's cached `optimal_workers` and real multi-worker ETA.
        - **Cross-stage (`--parallel-audio`):** When Step 1's `parallel` probe reported **`SUPPORTED`**, proactively **recommend `--parallel-audio` alongside `--redact-audio`** right in Step 2b's choice label, citing the measured `seq -> par` speedup factor (via ADK `ParallelAgent`: OCR || Gemma 4 Audio) and showing the overlapped combined ETA (`max(video_eta, audio_eta)` instead of `video_eta + audio_eta`). When Step 1's `parallel` probe reported **`NOT RECOMMENDED`** (or failed / was skipped), default to sequential (`--no-parallel-audio`) and do **not** recommend parallel overlap.
      - `--self-heal` (`--self-heal-max-iters`, default `2`): Opt-in ADK `LoopAgent` that runs targeted `2.0×` high-sensitivity re-OCR + adjacent-frame check on flagged VLM frames, patches `_redaction_report.json`, fast re-renders via `--segments-json`, and re-verifies only those frames.
      - `--no-person`: Disable English spaCy `PERSON` NER to cut UI/prose false positives.
      - `--cq 26`: Smaller output video under the 100 MB Gemini `read_file` limit (default `20`).
      - `--trace`: Export privacy-safe OpenTelemetry JSONL + Google Perfetto `.perfetto.json` for `ui.perfetto.dev` (`--trace-format jsonl|perfetto|both`, default `both`; optional `--trace-output`).
      - `--custom-terms`: Comma-separated PII blocklist or path to a `.txt` file (names/usernames only — never module or institution names).
      - `--static-mode`: Static-frame strategy when `--no-sample` is active: `tile` (default — `960×540` BGR max-channel `8×6` tile-grid diff + Dirty-ROI partial OCR + retroactive static-run backfill + 1-frame motion gap bridging), `legacy` (`320×180` gray), or `off` (OCR every frame, zero static skipping).
      - `--static-refresh-frames`: Force a fresh full-frame OCR after `N` consecutive static-reused frames (default `120` = 2s at 60 fps; `0` disables).
      - `--redact-faces`: Optional — detect and redact human faces using OpenCV Haar cascade (OFF by default).
      - `--no-redact-qr`: Disable OpenCV QR code redaction (QR redaction is **ON by default**).
      - `--mute-audio`: Optional — strip the entire audio track (`-an`) via FFmpeg (takes precedence over `--redact-audio`).
      - `--preview-frames`: Save annotated debug PNGs to `./debug_redactions/`.

    Keep these defaults unless the user asks to change them: `--gpu` (auto CUDA/NVENC with CPU fallback; `--no-gpu` forces CPU), `--workers 0` (auto-tune), and `--resume` (automatic checkpoint resume). For `--llm-guard-prompt`, copy `llm_guard_prompt.example.txt`, edit only the "Report…" and "Do NOT report…" lists following the Strict PII Scope above, and never add output-format instructions (the CLI appends a fixed protocol).

3. **Run Redaction**:
   - **If `Run in Google ADK Web UI (adk web)`** *(default in Default Mode, or chosen in Step 2b)* — **NEVER ask the user to copy-paste or manually run a command in `adk web`!** Always launch it programmatically:
     1. Check if port `8000` is already listening; if not, start `.\.venv\Scripts\adk.exe web --port 8000` in the background (`IsDaemon: true`).
     2. Create a live ADK session via `POST http://127.0.0.1:8000/apps/adk_redactor/users/user/sessions` (using `userId="user"` so it appears directly in the ADK Web UI) and immediately trigger the run via `POST http://127.0.0.1:8000/run_sse` in a background task with:
        ```json
        {
          "appName": "adk_redactor",
          "userId": "user",
          "sessionId": "<session_id>",
          "newMessage": {
            "role": "user",
            "parts": [{"text": "<video_path_and_selected_flags>"}]
          }
        }
        ```
     3. Immediately give the user the **direct clickable live session link** `http://127.0.0.1:8000/dev-ui/?app=adk_redactor&session=<session_id>` so they only click once to watch live Events, State, and Traces stream in real time (zero typing, zero copy-paste), while the agent waits for the background task to finish and then summarizes the final outputs below.
   - **If the user chose `Run in CLI terminal`**:
     Execute from the workspace root (prefer `.venv\Scripts\python.exe` if `.venv` exists):
     ```powershell
     python redact_video_pii.py "<input_video.mp4>" --ocr-model <mobile|server>
     ```
     Append `--ocr-engine tesseract`, `--sample --sample-fps 4.0`, `--no-gpu`, `--custom-terms`, `--no-person`, `--llm-guard`, `--redact-audio`, `--parallel-audio` / `--no-parallel-audio`, `--self-heal`, `--cq 26`, `--trace`, `--static-refresh-frames <N>`, `--preview-frames`, or `--output` as needed.

   After redaction finishes:
   - Confirm `<name>_redacted.mp4` was created and is non-empty.
   - Inspect `<name>_redaction_report.json` (zero raw PII text) and summarize `entity_summary`, `total_redaction_segments`, and `encoder` (`h264_nvenc` or `libx264`).
   - If `--llm-guard` was used, report the `llm_guard` block (`model`, `runtime`, `prompt`, `unique_lines_checked`, `spans_found`, `unparsed_lines`). A non-zero `unparsed_lines` means those lines were covered by the regex/NER recognizers only.
   - If `--redact-audio` was used, report the `audio_redaction` block (`model`, `runtime`, `mode`, `chunks_checked`, `total_audio_sec`, and `flagged_segments` timestamps + categories — zero raw spoken transcript text).
   - If `--trace` was enabled, **always give the user the clickable [`https://ui.perfetto.dev`](https://ui.perfetto.dev) link** alongside the generated `<output_stem>_redaction_trace.perfetto.json` path (100% client-side drag-and-drop, zero upload).
   - If `--preview-frames` was enabled, check `./debug_redactions/` for annotated debug PNGs.
   Immediately run Phase 2 Step 4; in Default Mode auto-run Step 6 (`keyframes`) if `vlm` succeeds with zero prompts, and in Custom Mode immediately call Step 5 `ask_question` in the same turn.

### Phase 2 — Post-Redaction Verification & Refinement *(ONLY after `<name>_redacted.mp4` exists)*

4. **Automatic Pre-Step: Local VLM Benchmark + 1-Pass Static Scan on `<name>_redacted.mp4` (No User Prompt)**:
   Run automatically without asking the user:
   ```powershell
   python redact_video_pii.py "<name>_redacted.mp4" --benchmark --benchmark-models "vlm" --scan-static
   ```
   - Computes exact `keyframes (exact)`, `non-static (exact)`, `0.5 / 1.0 / 2.0 FPS`, and `All frames` counts & ETAs (`Reused conv` vs `Fresh conv`) in one shot (uses per-machine hardware cache for VLM timing + 1 decode-only static pass).
   - If `vlm` fails or is unavailable, note the reason — **do NOT offer `Local Gemma 4 Vision` or `Both` in Step 5** (honoring the Strict Benchmark-Before-Pick Rule).
   - In **Default Mode**, skip Step 5 and immediately auto-run Step 6 (`--vlm-verify-only --vlm-verify-mode keyframes`) if `vlm` succeeded (or report Phase 1 complete if `vlm` is unavailable). In **Custom Mode**, immediately call `ask_question` for Step 5 in the same turn.

5. **Ask User to Pick Post-Redaction Verifier** *(Custom Mode ONLY — skipped in Default Mode)*:
   Use `ask_question` to choose — embedding the exact computed Local Gemma 4 Vision ETAs from Step 4 (`keyframes (N): Xs | non-static (M): Ys | 0.5/1.0/2.0 FPS | All frames`) directly inside the `Local Gemma 4 Vision` and `Both` choice labels whenever Step 4 succeeded:
   - **Local Gemma 4 Vision** *(100% offline, zero video egress — include exact computed ETAs from Step 4; omit if Step 4 failed/unavailable)*
   - **Cloud Gemini `read_file`** *(direct full-video multimodal QA)*
   - **Both** *(Local Gemma 4 Vision first → Cloud Gemini `read_file` second opinion — include exact computed ETAs from Step 4; omit if Step 4 failed/unavailable)*
   - **Done (Automated Only)** *(skip visual QA)*
   If **Local Gemma 4 Vision** or **Both** is selected, immediately call Step 6 `ask_question` in the same turn (never stop with a text-only summary).

6. **Run Local Gemma 4 Vision Verification** *(Default Mode autopilot, or Custom Mode if **Local Gemma 4 Vision** or **Both**)*:
   - In **Default Mode**, run `--vlm-verify-only --vlm-verify-mode keyframes` directly with zero prompt. In **Custom Mode**, call one `ask_question` to pick the **VLM sampling mode** (showing each option's exact Step 4 ETA) and then run `--vlm-verify-only`:
     - `keyframes` *(fastest — exact keyframe count & ETA from Step 4)*
     - `sample` *(`--vlm-verify-fps 0.5 / 1.0 / 2.0` — exact ETA from Step 4)*
     - `non-static` *(all changed frames — exact count & ETA from Step 4)*
     - `all` *(every raw frame — exact ETA from Step 4)*
   - Run standalone verification on `<name>_redacted.mp4` (**no OCR, no Presidio, no FFmpeg re-render**; runs via the unified **Google ADK + LiteRT-LM** multimodal adapter with 12-turn conversation reuse, emitting scrubbed `vlm.frame` ADK spans when `--trace` is passed):
     ```powershell
     python redact_video_pii.py "<name>_redacted.mp4" --vlm-verify-only --vlm-verify-mode <keyframes|sample|non-static|all> [--vlm-verify-fps <rate>]
     ```
     *(Updates `<name>_redaction_report.json` in place when that report exists alongside `*_redacted.mp4`; otherwise writes `<input_stem>_vlm_verification.json`.)*
   - Report the `vlm_verification` block (`model`, `runtime`, `mode`, `frames_checked`, `total_frames`, `passed`, and any `flagged_frames` timestamps `timestamp_sec` + `categories` — zero raw PII text).

7. **Cloud Gemini `read_file` Review & Refinement** *(if **Cloud Gemini `read_file`** or **Both**, or when refining flagged frames)*:
   - Read `<name>_redacted.mp4` (and/or the original `.mp4` video) **directly** with `read_file` to inspect the full video. **NEVER** sample, randomly pick, or extract PNG frames with FFmpeg/OpenCV as a substitute for reading the video, and never claim full-video verification from sampled frames.
   - When removing non-PII false positives, only drop segments whose `entity_types` is exactly `["URL"]`. Never drop a segment that also lists `EMAIL_ADDRESS`, `VTC_STUDENT_ID`, `PHONE_NUMBER`, a name type, or `LLM_PII`. Reports produced before the OCR-tolerant email patterns were added can label a damaged email as `URL`-only, so re-run detection instead of filtering an old report.
   - If any false positives (e.g., UI buttons) or missed PII (e.g., clipped table rows) are found, edit `<name>_redaction_report.json` (or write `<name>_masks.json` as a list of `{"x","y","w","h","t_start","t_end","entity_types"}` objects), fast re-render without re-running OCR/Presidio, and re-verify (with `--vlm-verify-only` and/or direct `read_file`):
     ```powershell
     python redact_video_pii.py "<input_video.mp4>" --segments-json "<name>_redaction_report.json"
     ```
