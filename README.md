# Privacy-First Video PII Redactor (`redact_video_pii.py`)

A **privacy-first, edge-to-cloud** Python CLI for Windows 11 that detects and redacts Personally Identifiable Information (PII) from `.mp4` screen recordings **locally at the edge first**—keeping raw unredacted pixels off external networks so verified, PII-free recordings and audit logs can safely unlock **Gemini** and **Google Cloud**.

Built for educators, engineers, and developer advocates working with bilingual (English + Traditional Chinese) portal recordings, the local edge pipeline combines:

- **OpenCV** frame streaming with **static-frame reuse** and crash-safe JSONL checkpoint/resume
- **RapidOCR** (PaddleOCR ONNX, default) with automatic NVIDIA CUDA GPU probing and CPU fallback—or optional **Tesseract OCR** (`eng` + `chi_tra`)
- **Microsoft Presidio** (offline spaCy NER + built-in recognizers) extended with custom Hong Kong / VTC recognizers (`VTC_STUDENT_ID`, `HK_ROMANIZED_NAME`, `ZH_PERSON`, optional `VTC_MODULE_CODE`, and `CUSTOM_TERM`)
- **FFmpeg** interval-merged solid-bar rendering (`h264_nvenc` auto-probe with `libx264` fallback) preserving original audio and resolution
- **Google Antigravity Agent Skill** ([`.agents/skills/video-pii-redactor/SKILL.md`](.agents/skills/video-pii-redactor/SKILL.md)) for guided pre-flight checks, strict PII guardrails, **Gemini** multimodal review, and fast `--segments-json` re-rendering

> **Read the engineering deep dive:** [Privacy-First Video PII Redaction with Google Antigravity, Gemini, and Google Cloud](docs/devto_google_developer_blog.md)

---

## Architecture

![Architecture Diagram](docs/assets/architecture_gcp_style.png)

Raw video pixels stay on your local machine from decode through FFmpeg encode. Once redacted, the PII-free `.mp4` and privacy-safe `AuditReport` JSON can safely flow to **Gemini** (multimodal verification, summarization, and Q&A) and **Google Cloud** (**Cloud Storage** for distribution, **Cloud Logging** + **BigQuery** for compliance dashboards, and **Vertex AI** for downstream AI).

To handle high-framerate screen recordings efficiently at the edge, full-frame mode compares consecutive downscaled (`320×180`) grayscale frames and reuses detections whenever the mean absolute pixel difference is below `0.25`.

![Static-Frame Reuse Flow](docs/assets/static_frame_reuse_flow.png)

---

## Setup (Windows 11)

### 1. Python Virtual Environment & Offline NLP Model

Python **3.10–3.12** is recommended for prebuilt spaCy / Presidio wheels.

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

`rapidocr-onnxruntime` is installed via [`requirements.txt`](requirements.txt) and runs on **CPU out of the box**.

For **optional NVIDIA GPU acceleration**, check your CUDA version with `nvidia-smi` and `nvcc --version`, then swap `onnxruntime` for `onnxruntime-gpu`:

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
| `--ocr-engine` | `rapidocr` | OCR backend: `rapidocr` (PaddleOCR ONNX, best for UI tables) or `tesseract`. |
| `--ocr-scale` | `1.0` (`rapidocr`) / `2.0` (`tesseract`) | Upscale factor before OCR (`1.0`–`4.0`). |
| `--gpu` / `--no-gpu` | `--gpu` | Auto-use NVIDIA GPU (CUDA OCR + `h264_nvenc`) when available; pass `--no-gpu` for CPU-only execution. |
| `--workers`, `-w` | `0` *(auto)* | Parallel OCR workers (`0` = hill-climbing auto-tune; caps: 2 for RapidOCR CUDA, `min(cpu_count, 8)` for RapidOCR CPU, `cpu_count` for Tesseract; manual range `1`–`64`). |
| `--resume` / `--no-resume` | `--resume` | Automatically resume from `<name>_redaction_checkpoint.jsonl` if a matching prior run was interrupted. |
| `--no-person` | `false` | Disable English spaCy NER `PERSON` detection to reduce false positives on UI labels. |
| `--custom-terms` | `None` | Comma-separated blocklist terms or path to a local UTF-8 `.txt` file (one term per line; `#` comments ignored). |
| `--redact-module-codes` | `false` | Also redact VTC/HKIIT module & class codes (e.g., `IT114105`, `SE3102`) as `VTC_MODULE_CODE`. |
| `--padding` | `6` | Pixel padding added to all four sides of detected bounding boxes (`0`–`50`). |
| `--min-score` | `0.4` | Minimum Presidio confidence score (`0.0`–`1.0`). |
| `--box-color` | `#111111` | Hex color for solid redaction bars in `box` mode. |
| `--preview-frames` | `false` | Save annotated debug PNGs (boxes + entity type/score, no raw text) into `./debug_redactions/`. |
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

**Zero-OCR fast re-render after editing the audit JSON:**
```powershell
python redact_video_pii.py .\lecture_recording.mp4 `
  --segments-json .\lecture_recording_redaction_report.json `
  --output .\lecture_recording_final.mp4
```

### Supported Entities

- **Built-in Presidio:** `PERSON` *(disabled with `--no-person`)*, `EMAIL_ADDRESS`, `PHONE_NUMBER`, `URL`
- **Custom HK / VTC recognizers:**
  - `VTC_STUDENT_ID` — 9-digit student IDs starting with `2`, or masked `XXddddddX`
  - `HK_ROMANIZED_NAME` — Cantonese / Mandarin Romanized names (Title Case or ALL CAPS)
  - `ZH_PERSON` — 2–4 character Traditional Chinese names with surname, label, or table-context heuristics (filtering common UI stopwords)
  - `VTC_MODULE_CODE` — Optional (`--redact-module-codes`), matches module/class codes
  - `CUSTOM_TERM` — Case-insensitive terms supplied via `--custom-terms`

---

## Using with Google Antigravity, Gemini & Google Cloud

This repository ships with a workspace Agent Skill at [`.agents/skills/video-pii-redactor/SKILL.md`](.agents/skills/video-pii-redactor/SKILL.md). When you ask Google Antigravity to redact PII from a local `.mp4` screen recording, the skill orchestrates an **edge-to-cloud privacy workflow**:

1. **Automated Pre-Flight Checks:** Verifies `.venv`, `requirements.txt`, an offline spaCy model, FFmpeg, NVIDIA GPU / CUDA version (choosing the matching `onnxruntime-gpu` package or keeping CPU `onnxruntime`), and Tesseract language packs if selected.
2. **Interactive Method Selection & Strict PII Scope:** Prompts you to choose between full-frame automated + review (recommended), full-frame automated only, or fast sampling, while enforcing strict PII boundaries (redacting names, student IDs, emails, phone numbers, and personal usernames—never course codes, institution names, UI labels, or terminal output).
3. **Local Edge Execution & Audit Reasoning:** Runs `redact_video_pii.py` locally with checkpoint/resume enabled and summarizes `entity_summary`, `total_redaction_segments`, and the encoder used from the privacy-safe JSON report—spotting noise such as `URL`-only false positives before any video leaves the device.
4. **Gemini Multimodal Review & Fast Re-Render Loop:** Inspects the redacted video with **Gemini** (multimodal video understanding), refines `<name>_redaction_report.json` to drop false positives or add missed boxes, and re-renders via `--segments-json` without repeating OCR/Presidio.
5. **Safe Google Cloud Integration (Optional):** Once verified PII-free, the redacted `.mp4` can be stored and distributed via **Cloud Storage**, processed downstream with **Vertex AI (Gemini)** for summarization or Q&A, and its privacy-safe `AuditReport` JSON (zero raw PII text) can be ingested into **Cloud Logging** and **BigQuery** for compliance reporting.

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

---

## Outputs & Privacy-Safe Audit Schema

- **`<name>_redacted.mp4`** *(or `--output`)* — Encoded with `h264_nvenc` (`-preset p4 -cq 20`) or `libx264` (`-preset medium -crf 20`), `yuv420p`, `-movflags +faststart`, and copied audio (`-c:a copy`).
- **`<name>_redaction_report.json`** *(saved alongside the input video)* — Privacy-safe JSON audit log recording metadata, counts, timestamps, entity types, and bounding boxes. **Raw PII text is never written to the report.**
- **`<name>_redaction_checkpoint.jsonl`** *(saved alongside the output video during execution)* — Incremental per-frame checkpoint enabling automatic `--resume` if interrupted; removed automatically once the final report is written.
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
