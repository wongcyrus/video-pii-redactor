---
name: video-pii-redactor
description: >-
  Redacts Personally Identifiable Information (PII) from local .mp4 screen recordings
  100% offline using OpenCV frame streaming/sampling, RapidOCR v3+ (PP-OCRv5 ONNX,
  unified Traditional/Simplified Chinese + English, cross-platform CPU or CUDA GPU with
  legacy rapidocr-onnxruntime fallback) or Tesseract OCR (eng + chi_tra), Microsoft
  Presidio (built-in + OCR-tolerant email/URL/phone patterns and Hong Kong/VTC student
  ID, Romanized name, and Chinese name recognizers), an optional in-process Gemma guard
  (Google ADK + LiteRT-LM), and FFmpeg (h264_nvenc with libx264 fallback). Use when the user asks
  to redact or mask PII, student IDs, names, emails, or sensitive portal info in an
  .mp4 video.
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

   | Option | Flags | Weights (ONNX) | Speed & Fit |
   | :--- | :--- | :--- | :--- |
   | **`PP-OCRv5 server`** | `--ocr-engine rapidocr --ocr-model server` *(default on CUDA GPU via `auto`)* | ~165 MB (`det 84 MB + rec 81 MB`) | Unified 繁/簡中 + EN, highest dense-UI/table accuracy (~420–560 ms/frame on RTX A5000 CUDA) |
   | **`PP-OCRv5 mobile`** | `--ocr-engine rapidocr --ocr-model mobile` *(default on CPU-only desktops via `auto`)* | ~20 MB (`det 4.6 MB + rec 15.9 MB`) | Unified 繁/簡中 + EN, lightweight tier (~255–390 ms/frame on RTX A5000 CUDA; faster than legacy PP-OCRv4; fast on CPU/macOS/ARM64) |
   | **`Tesseract OCR`** | `--ocr-engine tesseract` (`eng + chi_tra`, `2.0×` upscale) | System `tessdata` | CPU fallback when ONNX Runtime is unavailable |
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

> **Strict PII Scope:** Only redact actual PII — **person/student names** (English, Romanized, Chinese), **student IDs**, **emails**, **phone numbers**, and **personal usernames**. **Never** redact non-PII such as course/module codes (e.g., `IT114105`, `ITE3101`), class codes, institution names (`HKIIT`, `VTC`), generic URLs, UI labels, or code/terminal output.

1. **Ask the User to Pick Method, OCR Model & Settings** (unless they already specified flags or a method):
   Use `ask_question` with **3 concise questions** before running redaction:

   - **Q1 — Redaction Method:**
     - **Full-Frame Automated + Final Gemini Verification (Recommended)**: Process every frame with static-frame reuse and automatic checkpoint/resume (`python redact_video_pii.py "<input_video.mp4>"`), then follow Step 4 to read the video directly with `read_file`, refine `<name>_redaction_report.json` (removing any non-PII false positives and adding any missed names/student IDs), and re-render with `--segments-json` if needed.
     - **Full-Frame Automated Only (`--no-sample`)**: Process every frame with static-frame reuse and automatic checkpoint/resume without manual review (`python redact_video_pii.py "<input_video.mp4>"`).
     - **Fast Sampled (`--sample --sample-fps 2.0`, not recommended for strict privacy)**: Faster keyframe sampling, but carries risk of briefly exposing PII between sampled frames during fast UI transitions.

   - **Q2 — OCR Engine & Model Tier:**
     - **`Auto` (Recommended)**: `PP-OCRv5 server` (~165 MB) on CUDA GPU, `PP-OCRv5 mobile` (~20 MB) on CPU / ARM64 (`--ocr-engine rapidocr --ocr-model auto`).
     - **`PP-OCRv5 mobile`**: ~20 MB ONNX, faster than legacy PP-OCRv4, unified EN + 繁/簡中 (`--ocr-model mobile`).
     - **`PP-OCRv5 server`**: ~165 MB ONNX, maximum dense-UI / table accuracy (`--ocr-model server`).
     - **`Tesseract`**: CPU `eng + chi_tra` fallback (`--ocr-engine tesseract`, `2.0×` upscale).

   - **Q3 — Optional Settings (multi-select):**
     - `--llm-guard`: In-process Gemma 4 E2B via Google ADK + LiteRT-LM (~2.6 GB one-time import, Python 3.11–3.12, auto GPU/CPU, additive `LLM_PII` recall; never removes detections; optional `--llm-guard-model` and `--llm-guard-prompt`).
     - `--no-person`: Disable English spaCy `PERSON` NER to cut UI/prose false positives.
     - `--cq 26`: Smaller output video under the 100 MB Gemini `read_file` limit (default `20`).
     - `--trace`: Export privacy-safe OpenTelemetry JSONL + Google Perfetto `.perfetto.json` for `ui.perfetto.dev` (`--trace-format jsonl|perfetto|both`, default `both`; optional `--trace-output`).
     - `--custom-terms`: Comma-separated PII blocklist or path to a `.txt` file (names/usernames only — never module or institution names).
     - `--preview-frames`: Save annotated debug PNGs to `./debug_redactions/`.

   Additional CLI flags (keep defaults unless the user asks to change them):
   - `input_video`: Path to the target `.mp4` file.
   - `--gpu / --no-gpu`: Auto-uses NVIDIA CUDA + NVENC when available (default `--gpu`), with automatic CPU fallback if no GPU is present.
   - `--no-sample / --sample`: Processes every frame with static-frame reuse by default (`--no-sample`); pass `--sample --sample-fps 4.0` for faster keyframe sampling.
   - `--static-refresh-frames`: Force a fresh full-frame OCR after `N` consecutive static-reused frames (default `120` = 2s at 60 fps; `0` disables).
   - `--workers`: Parallel OCR workers (`0` = auto-tune, default).
   - `--resume / --no-resume`: Automatically resumes from `<name>_redaction_checkpoint.jsonl` if interrupted (default `--resume`).
   - `--llm-guard-prompt`: Path to a UTF-8 text file with a custom PII policy for the guard. Offer this when the recording is not a student portal or the user names extra categories (addresses, grades, patient numbers). Copy `llm_guard_prompt.example.txt`, edit only the "Report…" and "Do NOT report…" lists so they still follow the Strict PII Scope above, and never add output-format instructions (the CLI appends a fixed protocol). The prompt can only add `LLM_PII` boxes; it cannot switch off regex/Presidio detections.

2. **Run Redaction**:
   Execute the CLI from the workspace root (prefer `.venv\Scripts\python.exe` if `.venv` exists):
   ```powershell
   python redact_video_pii.py "<input_video.mp4>"
   ```
   Append `--ocr-model mobile|server`, `--ocr-engine tesseract`, `--sample --sample-fps 4.0`, `--no-gpu`, `--custom-terms`, `--no-person`, `--llm-guard`, `--cq 26`, `--trace`, `--preview-frames`, or `--output` as needed.

3. **Verify Outputs**:
   - Confirm `<name>_redacted.mp4` was created and is non-empty.
   - Inspect `<name>_redaction_report.json` (which logs timestamps, entity types, and coordinates without raw PII text) and summarize `entity_summary`, `total_redaction_segments`, and `encoder` used (`h264_nvenc` or `libx264`).
   - If `--llm-guard` was used, also report the `llm_guard` block (`model`, `runtime`, `prompt`, `unique_lines_checked`, `spans_found`, `unparsed_lines`). A non-zero `unparsed_lines` means those lines were covered by the regex/NER recognizers only.
   - When removing non-PII false positives, only drop segments whose `entity_types` is exactly `["URL"]`. Never drop a segment that also lists `EMAIL_ADDRESS`, `VTC_STUDENT_ID`, `PHONE_NUMBER`, a name type, or `LLM_PII`. Reports produced before the OCR-tolerant email patterns were added can label a damaged email as `URL`-only, so re-run detection instead of filtering an old report.
   - If `--preview-frames` was enabled, check `./debug_redactions/` for annotated debug PNGs.

4. **Final Gemini Verification & Refinement (Required Last Step)**:
   No local detector is perfect: OCR can miss text entirely (for example a row clipped at the frame edge), and then no pattern or local LLM can catch it. Always finish with this review unless the user explicitly chose the automated-only method.
   - Read `<name>_redacted.mp4` (and/or the original `.mp4` video) **directly** with `read_file` to inspect the full video.
   - **NEVER** sample, randomly pick, or extract PNG frames with FFmpeg/OpenCV as a substitute for reading the video, and never claim full-video verification from sampled frames.
   - If any false positives (e.g., UI buttons) or missed PII (e.g., dense table names/IDs) are visible, edit `<name>_redaction_report.json` (or write `<name>_masks.json` as a list of `{"x","y","w","h","t_start","t_end","entity_types"}` objects) to remove false positives and add missed boxes.
   - Re-render without re-running OCR/Presidio, then read `<name>_redacted.mp4` directly again with `read_file` to verify:
     ```powershell
     python redact_video_pii.py "<input_video.mp4>" --segments-json "<name>_redaction_report.json"
     ```
