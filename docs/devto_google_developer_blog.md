---
title: "Building a Zero-Cloud Video PII Redactor with Google Antigravity Skills and Local AI"
published: false
description: "How to pair Google Antigravity Agent Skills with offline OCR, Microsoft Presidio, and FFmpeg NVENC to redact PII from 1080p60 screen recordings without uploading raw pixels."
tags: googlecloud, ai, python, privacy
cover_image: https://raw.githubusercontent.com/wongcyrus/video-pii-redactor/main/docs/assets/cover_devto.png
---

When educators, developer advocates, and engineering teams record 1080p60 walkthroughs of student portals, internal dashboards, or live grading tools, sensitive data inevitably sneaks onto the screen—often in mixed English and Traditional Chinese layouts.

The standard reflex is to send the recording to a cloud video intelligence API or a SaaS redaction tool. For personally identifiable information (PII), that creates a privacy-by-design contradiction: **you have to upload unredacted PII to an external server just to remove it.**

This post walks through how we built a **zero-cloud, 100% offline Video PII Redactor** that keeps every raw video frame on local hardware while using **Google Antigravity** and a custom **Agent Skill** to orchestrate pre-flight checks, interactive configuration, guardrails, and iterative refinement.

## Table of Contents

- [Why a Hybrid Agentic Pattern Works for Privacy](#hybrid-agentic-pattern)
- [Engineering Deep Dive](#engineering-deep-dive)
- [Real-World Benchmark (1080p60 on RTX A5000)](#real-world-benchmark)
- [Honest Engineering Lessons from the Field](#engineering-lessons)
- [Optional Google Cloud Governance Pattern](#gcp-governance-pattern)
- [Quick Start (Windows PowerShell)](#quick-start)
- [Try Building Your Own Antigravity Skill](#closing-cta)

***

## Why a Hybrid Agentic Pattern Works for Privacy <a name="hybrid-agentic-pattern"></a>

Instead of treating AI orchestration and pixel processing as the same step, we split the architecture into two clear planes:

1. **Orchestration Plane (Google Antigravity + Agent Skill):** Guides environment verification, prompts for the right redaction strategy, enforces strict PII scope rules, inspects privacy-safe JSON audit metadata, and triggers fast re-renders.

2. **Execution Plane (100% Local CLI):** Runs OpenCV frame streaming, local OCR, offline Microsoft Presidio NLP, and FFmpeg hardware-accelerated encoding directly on the workstation. Offline environment variables (`HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`) ensure no accidental model downloads occur at runtime.

![End-to-end architecture diagram showing a two-plane design where Google Antigravity and a custom Agent Skill orchestrate a 100% local offline execution pipeline built with OpenCV, RapidOCR or Tesseract, Microsoft Presidio, and FFmpeg NVENC, producing a redacted MP4 and privacy-safe audit JSON.](https://raw.githubusercontent.com/wongcyrus/video-pii-redactor/main/docs/assets/architecture_gcp_style.png)
<figcaption>Figure 1: Two-plane architecture separating Google Antigravity orchestration from 100% local offline video processing.</figcaption>

### Encapsulating Workflow Guardrails in an Antigravity Skill

In Google Antigravity, custom skills live under `.agents/skills/<skill-name>/SKILL.md`. Our skill at `.agents/skills/video-pii-redactor/SKILL.md` turns a multi-step local video pipeline into a repeatable, safe engineering workflow:

- **Pre-flight checks:** Verifies `.venv`, a local spaCy English model (`en_core_web_lg`, `en_core_web_md`, or `en_core_web_sm`), `ffmpeg`, and optional CUDA packages (`onnxruntime-gpu`) matched to the detected CUDA Toolkit version (`12.x` vs. `13.x`) or CPU fallback.
- **Interactive method selection:** Offers three explicit modes before touching video—*Full-Frame Automated + Antigravity Review* (recommended), *Full-Frame Automated Only* (`--no-sample`), and *Fast Sampled* (`--sample --sample-fps 2.0`).
- **Strict PII scope policy:** Defines exactly what counts as PII and prevents over-redaction of non-sensitive UI or academic identifiers.
- **Safe verification loop:** Reads `<name>_redacted.mp4` and/or `<name>_redaction_report.json` to spot missed PII or false positives and re-renders directly from JSON without re-running OCR.

> [!IMPORTANT]
> **Strict PII Scope Rule:** Only redact actual PII—**person/student names** (English, Romanized, Traditional Chinese), **student IDs**, **emails**, **phone numbers**, and **personal usernames**. Never redact course/module codes, class codes, institution names, generic URLs, UI labels, or terminal output.

> [!WARNING]
> Fast keyframe sampling (`--sample --sample-fps 2.0`) reduces runtime, but carries a real risk of briefly exposing PII between sampled frames during fast scrolling or tab switches. Stick to the default full-frame mode (`--no-sample`) whenever strict privacy is required.

![Antigravity Agent Skill workflow diagram depicting pre-flight checks, interactive method selection, local CLI execution, output verification, and iterative JSON refinement with fast re-rendering.](https://raw.githubusercontent.com/wongcyrus/video-pii-redactor/main/docs/assets/antigravity_skill_workflow.png)
<figcaption>Figure 2: Step-by-step workflow encoded in <code>.agents/skills/video-pii-redactor/SKILL.md</code>.</figcaption>

***

## Engineering Deep Dive <a name="engineering-deep-dive"></a>

The local pipeline lives in a single Python CLI (`redact_video_pii.py`) built with Typer, Pydantic, Rich, OpenCV, RapidOCR/Tesseract, Microsoft Presidio, and FFmpeg. Below are the five mechanisms that make it practical on long 1080p60 screen captures.

### 1. OpenCV Streaming, Static-Frame Reuse & Crash-Safe Checkpointing

Screen recordings of dashboards and portals spend most of their runtime completely static or showing only subtle cursor movement. Running OCR on all 60 frames per second wastes massive compute.

In default full-frame mode (`--no-sample`), the pipeline streams frames sequentially, downscales each frame to a `320×180` grayscale thumbnail (`cv2.INTER_AREA`), and computes the mean absolute pixel difference against the last OCR'd frame:

```python
small_gray = cv2.cvtColor(
    cv2.resize(frame, (320, 180), interpolation=cv2.INTER_AREA),
    cv2.COLOR_BGR2GRAY,
)
if (
    last_ocr_gray is not None
    and last_ocr_frame_idx is not None
    and float(np.mean(cv2.absdiff(last_ocr_gray, small_gray))) < 0.25
):
    should_sample = False
    reused_from.append((frame_idx, timestamp, last_ocr_frame_idx))
else:
    should_sample = True
    last_ocr_gray = small_gray
    last_ocr_frame_idx = frame_idx
```

When a frame differs by less than `0.25` (on a 0–255 scale), it skips OCR and reuses the previous frame's detections directly.

Because a 10-minute 1080p60 run can still take roughly 20 minutes, every processed frame is appended immediately to `<name>_redaction_checkpoint.jsonl` with a configuration signature header:

```json
{"header": {"input_file": "...", "no_sample": true, "ocr_engine": "rapidocr", "entities": ["..."]}}
{"frame_idx": 0, "ts": 0.0, "detections": [{"x": 120, "y": 48, "w": 184, "h": 24, "entity_type": "EMAIL_ADDRESS", "score": 1.0}]}
```

If a run is interrupted, re-running the same command validates the `header` signature, skips already-processed frames, safely ignores any partially written trailing line, and deletes the checkpoint file once the final audit report is written.

![Static-frame reuse flowchart showing incoming 1080p60 frames downscaled to 320x180 grayscale and compared via mean absolute difference against a 0.25 threshold, skipping OCR on 90.7% of unchanged frames and sending only changed frames to RapidOCR and Presidio.](https://raw.githubusercontent.com/wongcyrus/video-pii-redactor/main/docs/assets/static_frame_reuse_flow.png)
<figcaption>Figure 3: Static-frame reuse decision path using 320×180 grayscale pixel differencing (<code>diff &lt; 0.25</code>).</figcaption>

### 2. Dual Local OCR Engine with Automatic CUDA Probing

Different UI recordings behave differently under OCR, so the CLI supports two local engines via `--ocr-engine`:

| Engine | Flag | Default Scale | Best For | Acceleration |
| :--- | :--- | :---: | :--- | :--- |
| **RapidOCR** (PaddleOCR ONNX) | `--ocr-engine rapidocr` *(default)* | `1.0×` | Dense portal tables, mixed CJK + English UI | Auto-probed CUDA GPU with CPU fallback |
| **Tesseract OCR** | `--ocr-engine tesseract` | `2.0×` | High-contrast text, classic `eng+chi_tra` workflows | Multi-threaded CPU (`OMP_THREAD_LIMIT=1`) |

On Windows, pip-installed NVIDIA wheels (`nvidia-*-cu12` / `cu13`) and system CUDA Toolkits are not always on `PATH`. Before running inference, `probe_rapidocr_cuda()` configures those DLL paths, verifies `CUDAExecutionProvider` is present in `onnxruntime.get_available_providers()`, instantiates a probe session, and confirms the detection session actually kept `CUDAExecutionProvider` before enabling GPU mode (pass `--no-gpu` to force CPU).

Both engines group detected tokens into **visual rows** (joining adjacent CJK characters without spaces) so Presidio sees full row context—for example, associating a Traditional Chinese name with a student ID in the same table row.

### 3. Offline Microsoft Presidio + Custom HK/VTC Recognizers

Standard English NER alone misses regional naming conventions and domain-specific IDs. `build_analyzer()` constructs a completely offline `AnalyzerEngine` using a locally installed spaCy model and layers custom recognizers on top of Presidio's built-in detectors (`EMAIL_ADDRESS`, `PHONE_NUMBER`, `URL`, and optional `PERSON`):

- **`VTC_STUDENT_ID`:** Matches 9-digit academic IDs (`\b2\d{8}\b`) and masked variants (`\bXX\d{6}X\b`) with portal context words (`student`, `id`, `sid`, `attendance`, `學號`, `學生`).
- **`HK_ROMANIZED_NAME`:** Matches common Hong Kong / Cantonese and Mandarin Romanized surnames in uppercase (no `(?i)` flag) followed by Title Case or ALL-CAPS given names (e.g., `CHAN Tai Man` or `CHAN TAI MAN`).
- **`ZH_PERSON` (`ChineseFullNameRecognizer`):** A heuristic recognizer for 2–4 character Traditional Chinese names appearing after explicit labels (`姓名:`, `學生:`, `Name:`) or alongside student-ID/table context, filtered against a stopword set of common UI words (`登入`, `學生`, `課程`, `出席`, etc.).
- **`CUSTOM_TERM` (`--custom-terms`):** Accepts a comma-separated list or a local `.txt` blocklist file for presenter names, usernames, or internal handles (scored at `0.95`).
- **Optional `VTC_MODULE_CODE` (`--redact-module-codes`):** Disabled by default to respect the strict PII scope rule.

You can also pass `--no-person` to disable spaCy's generic English `PERSON` NER when dense UI labels create false positives.

### 4. Temporal/Spatial Interval Merging & Hardware Rendering

Raw frame-level OCR naturally produces jittery 1–2 pixel shifts and occasional 1-frame hallucinations. `merge_redaction_intervals()` collapses redundant detections into continuous FFmpeg `drawbox` segments:

- Matches boxes with IoU `>= 0.45` (or centers within `10 px` and width/height ratios `>= 0.75`) across gaps up to `max_time_gap_sec = 0.10`.
- Unions their bounding boxes and entity types into a single `RedactionSegment`.
- In full-frame mode (`--no-sample`), drops isolated 1–2 frame OCR flicker shorter than `2.5 / fps` seconds (`~41.7 ms` at 60 fps).

For rendering, `build_filtergraph_script()` writes the `drawbox` chain to a temporary `.ffscript` file (avoiding Windows command-line length limits), and `select_filter_script_flag()` detects whether the installed FFmpeg build expects `-filter_complex_script` or FFmpeg 8/9+'s `-/filter_complex`. Hardware encoding probes `h264_nvenc` on a `256×256` `nullsrc` (NVENC rejects smaller probe frames) and falls back cleanly to `libx264`:

- **NVENC:** `-c:v h264_nvenc -preset p4 -cq 20 -pix_fmt yuv420p`
- **CPU fallback:** `-c:v libx264 -preset medium -crf 20 -pix_fmt yuv420p`
- **Audio & web playback:** `-c:a copy -movflags +faststart`

### 5. Zero-OCR Fast Re-Render Loop (`--segments-json`)

OCR is the bottleneck; encoding is fast. Passing `--segments-json` skips OCR and Presidio entirely and renders directly from either a full `<name>_redaction_report.json` or a standalone JSON list of `{"x","y","w","h","t_start","t_end","entity_types"}` segments. That turns post-processing tweaks into a ~95-second turnaround.

***

## Real-World Benchmark (1080p60 on RTX A5000) <a name="real-world-benchmark"></a>

We tested the full pipeline on a real anonymized 1080p60 portal walkthrough recorded on a Windows 11 workstation with an **NVIDIA RTX A5000**, using `--no-person`, RapidOCR CUDA (`--gpu`), and `h264_nvenc`.

| Metric | Result |
| :--- | ---: |
| Total Frames / Duration | `37,405` frames (`623.42s` / ~10m 23s) |
| Frames Skipped via Static-Frame Reuse | `33,936` frames (**90.7%**) |
| Unique Frames Sent to OCR | `3,469` frames (`9.3%`) |
| Raw Detections → Merged Segments | `327,756` → `618` continuous segments |
| OCR & Detection Time | `18m 30s` |
| FFmpeg NVENC Render Time | `1m 35s` |
| Total Wall Time (incl. setup/merge/report) | `20m 16s` |

### Raw Detection Breakdown by Entity Type

| Entity Type | Raw Frame Detections | Share |
| :--- | ---: | ---: |
| `URL` | `261,021` | `79.6%` |
| `EMAIL_ADDRESS` | `46,062` | `14.1%` |
| `HK_ROMANIZED_NAME` | `20,518` | `6.3%` |
| `VTC_STUDENT_ID` | `115` | `<0.1%` |
| `PHONE_NUMBER` | `40` | `<0.1%` |
| **Total** | **`327,756`** | **`100%`** |

Skipping **90.7%** of frames via the `320×180` pixel-diff check turned what would have been hours of OCR into an 18.5-minute pass while preserving frame-exact change detection.

***

## Honest Engineering Lessons from the Field <a name="engineering-lessons"></a>

### Lesson 1: URL False Positives vs. Strict PII Scope

When we audited the `618` merged segments in `<name>_redaction_report.json`, **`410` of `618` segments (`3,160.0s` cumulative duration)** were `URL`-only—mostly browser address bars, documentation links, and generic portal paths that aren't PII.

Because the JSON audit report contains **zero raw PII strings**, you can filter out non-PII segments safely with a quick PowerShell one-liner and re-render in **~95 seconds** without touching OCR:

```powershell
python -c "import json; r = json.load(open('demo_recording_redaction_report.json')); r['segments'] = [s for s in r['segments'] if set(s['entity_types']) != {'URL'}]; json.dump(r, open('demo_recording_strict_pii.json', 'w'), indent=2)"

python redact_video_pii.py .\demo_recording.mp4 --segments-json .\demo_recording_strict_pii.json -o .\demo_recording_redacted.mp4
```

> [!TIP]
> Filtering `set(s['entity_types']) != {'URL'}` keeps every `EMAIL_ADDRESS`, `HK_ROMANIZED_NAME`, `VTC_STUDENT_ID`, `PHONE_NUMBER`, and mixed-entity box intact while restoring clean, readable browser bars and navigation UI.

### Lesson 2: Gemini Multimodal Video Review Realities

Our skill's Step 4 uses Google Antigravity's native multimodal `read_file` tool (powered by Gemini) to review the redacted `.mp4` end-to-end rather than relying on cherry-picked PNG screenshots. In practice, two real-world constraints are worth planning around:

1. **The 100 MB file-size limit:** `read_file` enforces a 100 MB cap on video files. With `h264_nvenc -preset p4 -cq 20`, our already-compressed `62.1 MB` source recording re-encoded to **`108.3 MB`**, crossing the cap. Screen recordings contain sharp edges and flat colors, so bumping `-cq` (for example, to `26–28`) or capping bitrate brings the output comfortably under 100 MB while keeping text legible.

2. **Model video availability by environment:** Not every model routing configuration in a workspace exposes direct video ingestion at runtime. Pairing local playback review with the privacy-safe audit JSON and fast `--segments-json` re-renders keeps your verification loop reliable even when automated video review isn't available.

> [!NOTE]
> Even when an environment supports Gemini video inspection, keeping your final encoded `.mp4` under 100 MB avoids silent truncation or upload rejection during automated QA passes.

***

## Optional Google Cloud Governance Pattern <a name="gcp-governance-pattern"></a>

Even when strict compliance forbids uploading raw video frames, platform and security teams still want centralized auditability—*who* redacted *what* recording, *when*, with *which* encoder, and *how many* PII entities were masked.

Because `<name>_redaction_report.json` strips all raw PII text and stores only metadata, counts, timestamps, and bounding-box coordinates, organizations can optionally ingest **only the audit JSON** into **Google Cloud Logging** or **BigQuery** for compliance dashboards and retention reporting:

```mermaid
flowchart LR
    A["Raw 1080p60 .mp4 (100% Local)"] --> B["redact_video_pii.py (Offline OCR + Presidio + FFmpeg)"]
    B --> C["demo_recording_redacted.mp4 (Local Output)"]
    B --> D["demo_recording_redaction_report.json (Zero Raw PII)"]
    D -.->|Optional Ingestion| E["Google Cloud Logging (Audit Trail)"]
    E -.->|Log Sink| F["BigQuery (Compliance Metrics)"]
```

Here is what a privacy-safe `AuditReport` JSON record looks like:

```json
{
  "generated_at_utc": "2026-01-15T09:30:00+00:00",
  "mode": "box",
  "encoder": "h264_nvenc",
  "ocr_languages": "ch+en",
  "padding_px": 6,
  "sample_fps": 2.0,
  "scene_threshold": 12.0,
  "video": {
    "input_file": ".\\demo_recording.mp4",
    "output_file": ".\\demo_recording_redacted.mp4",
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
      "x": 412,
      "y": 196,
      "w": 228,
      "h": 28,
      "t_start": 14.25,
      "t_end": 28.60,
      "entity_types": ["VTC_STUDENT_ID"]
    }
  ]
}
```

> [!TIP]
> Before shipping audit logs to Cloud Logging or BigQuery, strip or hash `video.input_file` and `video.output_file` if your local directory names could reveal project or user identifiers.

***

## Quick Start (Windows PowerShell) <a name="quick-start"></a>

```powershell
# 1. Create virtual environment & install core offline dependencies
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 2. Download spaCy English model once for offline NLP
.\.venv\Scripts\python.exe -m spacy download en_core_web_sm

# 3. Verify FFmpeg is available (install if missing: winget install Gyan.FFmpeg)
ffmpeg -version | Select-Object -First 1

# 4. (Optional) Enable NVIDIA CUDA 12.x GPU acceleration for RapidOCR
.\.venv\Scripts\python.exe -m pip uninstall -y onnxruntime
.\.venv\Scripts\python.exe -m pip install "onnxruntime-gpu==1.22.0" nvidia-cudnn-cu12

# 5. Run full-frame PII redaction (static-frame reuse + checkpoint/resume enabled by default)
.\.venv\Scripts\python.exe redact_video_pii.py .\demo_recording.mp4 --no-person

# 6. Optional: Fast re-render after editing the privacy-safe audit JSON
.\.venv\Scripts\python.exe redact_video_pii.py .\demo_recording.mp4 --segments-json .\demo_recording_redaction_report.json
```

***

## Try Building Your Own Antigravity Skill <a name="closing-cta"></a>

Pairing **Google Antigravity Agent Skills** with deterministic, local-first CLI tools gives you the best of both worlds: conversational setup, explicit privacy guardrails, and rapid iteration—without sacrificing data residency.

If you already maintain a sensitive local workflow—video processing, log scrubbing, dataset anonymization, or compliance reporting—try wrapping it in a `.agents/skills/<your-skill>/SKILL.md` file with clear pre-flight checks, strict scope rules, and a machine-readable audit output. You get an AI collaborator that stays strictly inside the guardrails you define.
