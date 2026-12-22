---
name: video-pii-redactor
description: >-
  Redacts Personally Identifiable Information (PII) from local .mp4 screen recordings
  100% offline using OpenCV frame streaming/sampling, RapidOCR (PaddleOCR ONNX, with
  automatic CUDA GPU or CPU fallback) or Tesseract OCR (eng + chi_tra), Microsoft
  Presidio (built-in + Hong Kong/VTC student ID, Romanized name, and Chinese name
  recognizers), and FFmpeg (h264_nvenc with libx264 fallback). Use when the user asks
  to redact or mask PII, student IDs, names, emails, or sensitive portal info in an
  .mp4 video.
---

# Video PII Redactor Skill

This skill guides you through running [redact_video_pii.py](../../../redact_video_pii.py) to detect and redact PII in `.mp4` screen captures 100% locally offline.

## Pre-Flight Checks & Dependency Installation

Before running redaction, verify and ensure every required dependency is installed:

1. **Python Virtual Environment & Packages**:
   - Check if `.venv\Scripts\python.exe` exists; if not, create it (Python 3.10–3.12 recommended):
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
   - `rapidocr-onnxruntime` is included in `requirements.txt` and works out of the box on **CPU-only** machines.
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

## Procedure

> **Strict PII Scope:** Only redact actual PII — **person/student names** (English, Romanized, Chinese), **student IDs**, **emails**, **phone numbers**, and **personal usernames**. **Never** redact non-PII such as course/module codes (e.g., `IT114105`, `ITE3101`), class codes, institution names (`HKIIT`, `VTC`), generic URLs, UI labels, or code/terminal output.

1. **Ask the User to Pick the Redaction Method** (unless they already specified flags or a method):
   Use `ask_question` to let the user choose between:
   - **Full-Frame Automated + Antigravity Review (Recommended)**: Process every frame with static-frame reuse and automatic checkpoint/resume (`python redact_video_pii.py "<input_video.mp4>"`), then follow Step 4 to read the video directly with `read_file`, refine `<name>_redaction_report.json` (removing any non-PII false positives and adding any missed names/student IDs), and re-render with `--segments-json` if needed.
   - **Full-Frame Automated Only (`--no-sample`)**: Process every frame with static-frame reuse and automatic checkpoint/resume without manual review (`python redact_video_pii.py "<input_video.mp4>"`).
   - **Fast Sampled (`--sample --sample-fps 2.0`, not recommended for strict privacy)**: Faster keyframe sampling, but carries risk of briefly exposing PII between sampled frames during fast UI transitions.

   Also confirm any optional parameters the user wants:
   - `input_video`: Path to the target `.mp4` file.
   - `--ocr-engine`: `rapidocr` (default, best for dense UI tables) or `tesseract`.
   - `--gpu / --no-gpu`: Auto-uses NVIDIA CUDA + NVENC when available (default `--gpu`), with automatic CPU fallback if no GPU is present.
   - `--no-sample / --sample`: Processes every frame with static-frame reuse by default (`--no-sample`); pass `--sample --sample-fps 4.0` for faster keyframe sampling.
   - `--workers`: Parallel OCR workers (`0` = auto-tune, default).
   - `--resume / --no-resume`: Automatically resumes from `<name>_redaction_checkpoint.jsonl` if interrupted (default `--resume`).
   - `--custom-terms`: Comma-separated blocklist or path to a `.txt` file for specific PII terms (e.g., `"Wong Chun Yin, Cyrus,cywong"`). Do not include non-PII terms like institution or module names.
   - `--no-person`: Disable English NER `PERSON` detection to reduce false positives on UI labels.
   - `--preview-frames`: Add when the user wants to inspect `./debug_redactions/` PNGs before/after encoding.

2. **Run Redaction**:
   Execute the CLI from the workspace root (prefer `.venv\Scripts\python.exe` if `.venv` exists):
   ```powershell
   python redact_video_pii.py "<input_video.mp4>"
   ```
   Append `--sample --sample-fps 4.0`, `--no-gpu`, `--custom-terms`, `--no-person`, `--preview-frames`, or `--output` as needed.

3. **Verify Outputs**:
   - Confirm `<name>_redacted.mp4` was created and is non-empty.
   - Inspect `<name>_redaction_report.json` (which logs timestamps, entity types, and coordinates without raw PII text) and summarize `entity_summary`, `total_redaction_segments`, and `encoder` used (`h264_nvenc` or `libx264`).
   - If `--preview-frames` was enabled, check `./debug_redactions/` for annotated debug PNGs.

4. **Antigravity Review & Refinement (Optional / High-Accuracy Pass)**:
   - Read `<name>_redacted.mp4` (and/or the original `.mp4` video) **directly** with `read_file` to inspect the full video.
   - **NEVER** sample, randomly pick, or extract PNG frames with FFmpeg/OpenCV as a substitute for reading the video, and never claim full-video verification from sampled frames.
   - If any false positives (e.g., UI buttons) or missed PII (e.g., dense table names/IDs) are visible, edit `<name>_redaction_report.json` (or write `<name>_masks.json` as a list of `{"x","y","w","h","t_start","t_end","entity_types"}` objects) to remove false positives and add missed boxes.
   - Re-render without re-running OCR/Presidio, then read `<name>_redacted.mp4` directly again with `read_file` to verify:
     ```powershell
     python redact_video_pii.py "<input_video.mp4>" --segments-json "<name>_redaction_report.json"
     ```
