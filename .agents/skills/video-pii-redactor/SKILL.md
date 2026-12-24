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

   *(Exact `ms/frame` depends on your machine — use `--benchmark` in Procedure Step 2 to measure real local timings before committing to a full run.)*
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

Always follow this **Two-Phase Fresh-Start Workflow**: never assume prior run data, never decode the whole video during `--benchmark`, and never ask for VLM verification sampling before `<name>_redacted.mp4` exists.

> **Strict Benchmark-Before-Pick Rule:** Every selectable local model must be offered in Step 1's benchmark step, and **any model NOT benchmarked in Step 2 (or that failed/was skipped during Step 2) MUST NOT be offered for selection in Step 3** — unless the user explicitly chose **"Skip benchmark"** in Step 1.

> **Always Show Estimated Time on Every Question (Computed, Never Guessed):** Every `ask_question` option across both Phase 1 and Phase 2 MUST display a concrete estimated duration computed **strictly from measured benchmark timings or exact sampling/header math** (`frames × ms/frame`, `chunks × ms/chunk`, `batches × ms/batch`, `total_frames × scan_ms_per_frame`) — **never hardcoded guesses or invented ranges**:
> - **Step 1 (Benchmark):** If a per-machine cache already exists, note `cached lookup (0 frames decoded)`; if no cache exists yet, state that it measures `3 seeked frames / 3 audio chunks per model` (do not invent a wall-clock range before measuring).
> - **Step 2b (`--scan-static`):** Show the computed decode-only scan duration (`total_frames × scan_ms_per_frame` from the benchmark).
> - **Step 3 (Final settings):** Show the computed ETA on every OCR model, sampling/static mode (`Tile mode (exact)` once `--scan-static` has run, or exact `1.0 FPS` / `2.0 FPS` / `All frames` bounds if skipped), `--llm-guard`, and `--redact-audio`.
> - **Step 5 & Step 6 (Phase 2):** Show the benchmark- or sampling-derived ETA for the VLM benchmark, optional `--scan-static`, and every VLM sampling mode (marking `keyframes` / `non-static` exact once `--scan-static` runs, or showing exact `0.5 / 1.0 / 2.0 FPS` / `All frames` bounds if skipped).

> **Continuous Progression Rule (NEVER Stop Between Steps):** Never end a turn with a text-only summary whenever another step or `ask_question` follows in the active workflow. Always chain every transition **in the exact same turn**:
> - Step 2 (`--benchmark`) finishes -> present benchmark summary AND **immediately call `ask_question` for Step 2b** (`--scan-static`).
> - Step 2b (`--scan-static` or skip) finishes -> **immediately call `ask_question` for Step 3** (final settings).
> - Step 4 finishes -> summarize Phase 1 outputs, run Step 5a (`--benchmark --benchmark-models "vlm"`), AND **immediately call `ask_question` for Step 5b** (verifier picker).
> - Step 5b returns `Local Gemma 4 Vision` or `Both` -> **immediately call `ask_question` for Step 6** (`--scan-static` for VLM / sampling mode) — NEVER end the turn with text only!
> - Only end a turn without `ask_question` when: (a) a background run was just started and you are handing the live `adk web` link while waiting for completion, (b) the user chose `Done (Automated Only)` in Step 5b, or (c) final verification and any requested refinement in Step 6/Step 7 has completed.

### Phase 1 — OCR & Guard Benchmark & Redaction (on `<input_video.mp4>`)

1. **Ask User to Pick Phase 1 Candidate Models to Benchmark** (skip to Step 3 if the user already specified exact flags):
   Use `ask_question` to let the user choose which Phase 1 candidates to test on their hardware, placing **`Benchmark all Phase 1 models`** first as the default recommended one-click option (plus individual candidates for custom subsets, and **"Skip benchmark"**). **Only models selected here and successfully benchmarked in Step 2 will be offered in Step 3** (unless **"Skip benchmark"** is chosen):
   - **`(Recommended) Benchmark all Phase 1 models`** (`v5-server,v5-mobile,tesseract,llm-guard,audio`): Tests every installed Phase 1 OCR, text-guard, and audio model in one click (gracefully skips any optional model that isn't installed).
   - **`PP-OCRv5 mobile`** (`v5-mobile`): ~20 MB ONNX, fast, unified EN + 繁/簡中.
   - **`PP-OCRv5 server`** (`v5-server`): ~165 MB ONNX, highest dense-UI / table accuracy.
   - **`Tesseract`** (`tesseract`): CPU `eng + chi_tra` fallback (`2.0×` upscale).
   - **`Gemma 4 E2B text guard`** (`llm-guard`, `--llm-guard`): ~2.6 GB LiteRT-LM (Python 3.11–3.12, auto GPU/CPU), in-process second-pass OCR text check — measures init time, `ms/batch` (16 lines), `ms/unique line`, and unique-line ETAs.
   - **`Gemma 4 E2B audio PII filter`** (`audio`, `--redact-audio`): ~2.6 GB LiteRT-LM native audio (zero Whisper needed; Python 3.11–3.12, auto GPU/CPU), surgical mute/bleep of spoken PII — measures init time, `ms / 3s chunk`, real-time speed factor, and `~70% speech est.` / `100% continuous speech` ETAs.
   - **Skip benchmark**: Proceed directly to Step 3 without local benchmark numbers (explicit exception allowing Step 3 to list all installed models).

2. **Run Instant Hardware Benchmark — Zero Guessing** (unless the user skipped benchmarking):
   Checks the **per-machine hardware benchmark cache** first (keyed by GPU/CPU + resolution bucket, zero PII or video paths stored). On a cache hit, **zero frames are decoded and zero models are loaded** — instant ETAs are printed from video header metadata alone (`< 0.2s` lookup; pass `--refresh-benchmark` to re-measure). On a cache miss, reads header metadata only and seeks directly to 3 evenly spaced frames (`15%`, `50%`, `85%`) and, when `audio` is selected, three `3.0s` audio chunks (`15%`, `50%`, `85%`) — **zero full-video/audio scan**, zero raw PII or transcript logged, and does not create or modify `<name>_redacted.mp4` or `<name>_redaction_report.json`:
   ```powershell
   python redact_video_pii.py "<input_video.mp4>" --benchmark --benchmark-models "<selected>"
   ```
   *(Valid tokens: `v5-mobile`, `v5-server`, `tesseract`, `llm-guard`, `audio`, `vlm`, `parallel`. Omitting `--benchmark-models` defaults to **all 5 Phase 1 models**: `"v5-mobile,v5-server,tesseract,llm-guard,audio"`, gracefully skipping any optional model not installed — and automatically runs the **`parallel`** OCR || Audio concurrency probe when both OCR and `audio` succeed. Pass `--refresh-benchmark` to bypass the local cache.)*
   Present the **exact** multi-worker effective `ms/frame` (**`Eff. ms/frame`**), **`Opt. Workers`** (`--workers N`, auto-swept across `1, 2, 4, ...` capped at **`<= 75%` VRAM** to avoid paging cliffs and auto-applied by `--workers 0`), **per-worker OCR VRAM + Gemma 4 VRAM**, both **`OCR only`** and co-resident **`OCR + --llm-guard`** worker budgets (`ocr_sweep_version = 3`), and exact `1.0 FPS`, `2.0 FPS`, and `All frames` OCR ETAs (zero `~15%` guessing), plus the **Local Gemma 4 Text Guard** table (`init time`, `ms/batch`, `ms/unique line`, `50 / 150 / 500 / 1,000` unique-line ETAs), the **Local Gemma 4 Audio PII** table (`init time`, `ms / 3s chunk`, real-time speed factor, `~70% speech est.`, `100% continuous speech` ETAs), the **`Parallel Execution (ADK ParallelAgent: OCR || Gemma 4 Audio)`** result (`SUPPORTED` + measured `seq -> par` speedup factor, or `NOT RECOMMENDED — using sequential` — carry **both** `optimal_workers` and the `parallel` probe directly into Step 3 as recommendations), and the **exact estimated time to run `--scan-static`** (`~Xs` for this video's frame count, zero AI/OCR). Immediately proceed to Step 2b `ask_question` in the same turn.

2b. **Ask User About Optional 1-Pass Exact Static-Frame Analysis (`--scan-static`)**:
   Show the user the exact estimated scan duration printed in Step 2 (`~Xs`, decode + tile-diff only, zero AI/OCR) and use `ask_question`:
   - **Yes — Run `--benchmark --scan-static`**: Execute one decode-only pass (instant hardware cache + exact static/motion counts):
     ```powershell
     python redact_video_pii.py "<input_video.mp4>" --benchmark --scan-static
     ```
     Present the exact `static` / `dirty-ROI` (with avg area %) / `full-frame OCR` / `VLM keyframes` counts and the **`Tile mode (exact)`** ETA column.
   - **No — Skip static scan**: Proceed directly to Step 3 using the exact `1.0 FPS` / `2.0 FPS` / `All frames` ETAs.
   Immediately proceed to Step 3 `ask_question` in the same turn.

3. **Ask User to Pick Final OCR Model, Sampling, Execution Interface & Redaction Flags** (**No-Benchmark-No-Pick Rule**):
   Use `ask_question` to confirm:
   - **Execution Interface:**
     - **Run in CLI terminal** *(standard headless execution with Rich progress banners)*
     - **Run in Google ADK Web UI (`adk web`)** *(live browser streaming of every frame batch, audio chunk, FFmpeg milestone, and VLM frame at `http://127.0.0.1:8000`)*
   - **OCR Model:** Offer **ONLY** the OCR models that were selected in Step 1 and succeeded in Step 2, each labeled with its benchmarked **`optimal_workers`** (`--workers N`, auto-used by `--workers 0`), real multi-worker **`Eff. ms/frame`**, and ETAs. Do **NOT** list unbenchmarked or failed OCR models as selectable choices.
   - **OCR Sampling:** `--no-sample` *(all non-static frames, recommended)* vs `--sample --sample-fps <rate>` *(faster keyframe sampling; risks brief leaks during rapid transitions)*.
   - **Redaction Flags (multi-select):**
     - `--llm-guard`: Offer **ONLY** if `llm-guard` was selected in Step 1 and succeeded in Step 2 (include its measured init time, `ms/batch`, `ms/unique line`, and unique-line ETAs; adds `LLM_PII` boxes, never removes detections; optional `--llm-guard-model` and `--llm-guard-prompt`). Runs as a **two-stage deferred bulk pass**: **Stage 1a** runs OCR + Presidio non-stop at full GPU worker speed (no per-frame LLM stalls, no OCR/Gemma VRAM overlap), closes the GPU OCR pool (releasing 100% of OCR VRAM), and **Stage 1b** loads Gemma 4 Text Guard lazily to scan all deduplicated unique OCR lines in packed 16-line batches (streaming live `llm_guard` batch events in `adk web`). **If `llm-guard` was not benchmarked or failed/was skipped in Step 2, omit `--llm-guard` from Step 3's options.**
     - `--redact-audio` (`--audio-redact-mode mute|bleep`): Offer **ONLY** if `audio` was selected in Step 1 and succeeded in Step 2 (include its measured init time, `ms / 3s chunk`, real-time factor, and speech ETAs; surgically mutes or 1 kHz-bleeps spoken PII using LiteRT-LM + Gemma 4 E2B native audio). **If `audio` was not benchmarked or failed/was skipped in Step 2, omit `--redact-audio` from Step 3's options.**
     - `--parallel-audio` / `--no-parallel-audio`: **Benchmark-Driven Parallel Recommendations** (carry **both** Step 2 parallel findings into Step 3):
       - **Intra-stage (`--workers`):** `--workers 0` automatically applies the full `OCR only` GPU worker budget (since deferred `--llm-guard` loads strictly after OCR closes, freeing 100% of OCR VRAM; co-resident budgets remain reported by `--benchmark` for preloaded usage), dynamically calibrates GPU OCR sessions at startup (**`<= 80%` VRAM ceiling**), and evicts excess GPU ONNX sessions mid-run if live VRAM crosses **`88%`** (emitting live `vram_scale` events in `adk web`). Display each OCR model's cached `optimal_workers` and real multi-worker ETA.
       - **Cross-stage (`--parallel-audio`):** When Step 2's `parallel` probe reported **`SUPPORTED`**, proactively **recommend `--parallel-audio` alongside `--redact-audio`** right in Step 3's choice label, citing the measured `seq -> par` speedup factor (via ADK `ParallelAgent`: OCR || Gemma 4 Audio) and showing the overlapped combined ETA (`max(video_eta, audio_eta)` instead of `video_eta + audio_eta`). When Step 2's `parallel` probe reported **`NOT RECOMMENDED`** (or was not benchmarked / failed), default to sequential (`--no-parallel-audio`) and do **not** recommend parallel overlap.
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

   *(Exception: only if the user explicitly chose **"Skip benchmark"** in Step 1 may Step 3 list all installed OCR models, `--llm-guard`, and `--redact-audio` without local benchmark numbers.)*

   Keep these defaults unless the user asks to change them: `--gpu` (auto CUDA/NVENC with CPU fallback; `--no-gpu` forces CPU), `--workers 0` (auto-tune), and `--resume` (automatic checkpoint resume). For `--llm-guard-prompt`, copy `llm_guard_prompt.example.txt`, edit only the "Report…" and "Do NOT report…" lists following the Strict PII Scope above, and never add output-format instructions (the CLI appends a fixed protocol).

4. **Run Redaction**:
   - **If the user chose `Run in Google ADK Web UI (adk web)`** (or asked to watch live in the browser) — **NEVER ask the user to copy-paste or manually run a command in `adk web`!** Always launch it programmatically:
     1. Check if port `8000` is already listening; if not, start `.\.venv\Scripts\adk.exe web --port 8000` in the background (`IsDaemon: true`).
     2. Create a live ADK session via `POST http://127.0.0.1:8000/apps/adk_redactor/users/user/sessions` (using `userId="user"` so it appears directly in the ADK Web UI) and immediately trigger the run via `POST http://127.0.0.1:8000/run_sse` in a background task with:
        ```json
        {
          "appName": "adk_redactor",
          "userId": "user",
          "sessionId": "<session_id>",
          "newMessage": {
            "role": "user",
            "parts": [{"text": "<video_path_and_step3_flags>"}]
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
   Immediately run Step 5a and call Step 5b `ask_question` in the same turn.

### Phase 2 — Post-Redaction Verification & Refinement *(ONLY after `<name>_redacted.mp4` exists)*

5a. **Run Instant Local VLM Benchmark FIRST (before asking the user to pick a verifier)**:
    Run the instant VLM benchmark directly on `<name>_redacted.mp4` (uses the per-machine hardware benchmark cache for instant lookup with `0` frames decoded when already measured, or seeks 3 frames on a cache miss — pass `--refresh-benchmark` to re-measure):
    ```powershell
    python redact_video_pii.py "<name>_redacted.mp4" --benchmark --benchmark-models "vlm"
    ```
    - If `vlm` succeeds, record the measured `ms/frame`, exact `0.5 FPS`, `1.0 FPS`, `2.0 FPS`, and `All frames` ETAs (`Reused conv` vs `Fresh conv`), plus the exact `--scan-static` duration (`total_frames × scan_ms_per_frame`, zero AI/OCR).
    - If `vlm` fails or is unavailable, note the reason — **do NOT offer `Local Gemma 4 Vision` or `Both` in Step 5b** (honoring the Strict Benchmark-Before-Pick Rule).

5b. **Ask User to Pick Post-Redaction Verifier**:
    Use `ask_question` to choose — embedding the **real computed Local Gemma 4 Vision ETAs** (`0.5 / 1.0 / 2.0 FPS`, `All frames`, and `--scan-static` ETA) directly inside the `Local Gemma 4 Vision` and `Both` choice labels whenever Step 5a succeeded:
    - **Local Gemma 4 Vision** *(100% offline, zero video egress — include computed ETAs from Step 5a; omit if Step 5a failed/unavailable)*
    - **Cloud Gemini `read_file`** *(direct full-video multimodal QA)*
    - **Both** *(Local Gemma 4 Vision first → Cloud Gemini `read_file` second opinion — include computed ETAs from Step 5a; omit if Step 5a failed/unavailable)*
    - **Done (Automated Only)** *(skip visual QA)*
    If **Local Gemma 4 Vision** or **Both** is selected, immediately call Step 6 `ask_question` in the same turn (never stop with a text-only summary).

6. **Run Local Gemma 4 Vision Verification** *(if **Local Gemma 4 Vision** or **Both**)*:
   - Using the Step 5a numbers (zero `~15%` guessing), ask whether to run `--benchmark --benchmark-models "vlm" --scan-static` first for **exact** `keyframes` & `non-static` counts/ETAs (showing the computed `--scan-static` duration from Step 5a) or skip straight to choosing a sampling mode, then use `ask_question` to pick the **VLM sampling mode** (showing each option's computed ETA):
     - `keyframes` *(fastest — scene changes only; exact count & ETA once `--scan-static` runs)*
     - `sample` *(`--vlm-verify-fps 0.5 / 1.0 / 2.0`)*
     - `non-static` *(all changed frames; exact count & ETA once `--scan-static` runs)*
     - `all` *(every raw frame)*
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
