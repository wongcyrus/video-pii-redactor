---
title: "Privacy-Safe Observability for Local AI with OpenTelemetry, Google ADK, and Perfetto"
series: "Privacy-First Video PII Redaction"
published: true
description: "How we traced a local OCR + Gemma 4 + Google ADK pipeline into OpenTelemetry JSONL and Google Perfetto flamegraphs—with zero raw PII leaking into traces."
tags: opentelemetry, ai, python, privacy
cover_image: https://raw.githubusercontent.com/wongcyrus/video-pii-redactor/main/docs/assets/cover_devto_3.png
---

This is Part 3 of our **Privacy-First Video PII Redaction** series:

- [Part 1: Privacy-First Video PII Redaction with Google Antigravity and Gemini](https://dev.to/gde/privacy-first-video-pii-redaction-with-google-antigravity-and-gemini-5fa3)
- [Part 2: Hardening Video PII Redaction with Gemma 4, Google ADK, and LiteRT-LM](https://dev.to/gde/hardening-video-pii-redaction-with-gemma-4-google-adk-and-litert-lm-33f8)
- [Part 4: Zero-Egress Multimodal Video PII Redaction with Gemma 4 E2B on LiteRT-LM](https://dev.to/gde/zero-egress-multimodal-video-pii-redaction-with-gemma-4-e2b-on-litert-lm-3gdh)
- [Part 5: Scaling Local Google ADK Multi-Agent Video Pipelines](https://dev.to/gde/scaling-local-google-adk-multi-agent-video-pipelines-live-adk-web-streaming-gpu-vram-eviction--2ii7)

Once Part 2 added text-aware static-frame reuse, hardened Presidio rules, and an in-process **Gemma 4 E2B** guard (`--llm-guard`) orchestrated by **Google ADK**, a single 23.45-second 1080p60 clip took **`6m 27s`** on an NVIDIA RTX A5000.

Without observability, you are left guessing: *Was RapidOCR slow? Was Google ADK adding overhead? Were we re-checking the same UI lines on Gemma 4?*

Yet turning on standard LLM tracing introduces the exact privacy bug our pipeline exists to prevent: **by default, GenAI and agent telemetry captures raw prompts and completions—which would dump unredacted student PII straight into trace logs.**

This post shows how we added **100% local, privacy-scrubbed OpenTelemetry tracing** and **Google Perfetto (`ui.perfetto.dev`) flamegraph export**—and what our real traced 1080p60 run revealed (including a concrete **`~2.8×` speedup opportunity**).

## Table of Contents

- [Defense-in-Depth Telemetry Scrubbing](#privacy-scrubbing)
- [Unifying Local Pipeline Spans with Google ADK Auto-Spans](#unified-tracing)
- [Client-Side Flamegraphs with Google Perfetto](#perfetto-export)
- [What Our Real 1080p60 Trace Revealed](#real-trace-findings)
- [Privacy Audit Proof](#privacy-audit)
- [Quick Start (Windows PowerShell)](#quick-start)
- [Series Wrap-Up & Try It Yourself](#closing-cta)

***

## Defense-in-Depth Telemetry Scrubbing <a name="privacy-scrubbing"></a>

When `--trace` is enabled, `redact_video_pii.py` enforces privacy across three independent layers before a single byte hits disk:

1. **Disable content capture at the source:** At module import, the CLI sets `ADK_CAPTURE_MESSAGE_CONTENT_IN_SPANS=false`. When `--trace` is active, `_trace_session()` forcibly sets both `ADK_CAPTURE_MESSAGE_CONTENT_IN_SPANS` and `OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT` to `"false"` before any ADK agent executes.
2. **Scrub span attributes twice (`PrivacyScrubSpanProcessor` + `_scrub_trace_attributes`):** Any attribute whose lowercased key contains `prompt`, `completion`, `content`, `message`, `request`, `response`, `body`, `ocr_text`, or `input_text`—or starts with `gen_ai.prompt`, `gen_ai.completion`, or `gcp.vertex.agent.llm_`—is dropped completely. Only structural and numeric metrics survive (`frame_idx`, `token_count`, `cache_hits`, `uncached_lines`, `spans_found`, `unparsed_lines`, `duration_ms`, `encoder`, `cq`, `output_bytes`, `model`, `runtime`).
3. **Sanitize local filesystem paths:** `_TRACE_LOCAL_PATH_RE` replaces Windows and POSIX user/home paths (for example, `C:\Users\alice\Videos\demo.mp4` or `/home/alice/demo.mp4`) with basenames only (`demo.mp4`), keeping local usernames and directory trees out of shared trace files.

When `--trace` is off—or if `opentelemetry-sdk` is not installed—the CLI falls back cleanly to a zero-overhead `_NoOpTracer` / `_NoOpSpan` context manager and logs a helpful warning rather than crashing.

[![Three-zone OpenTelemetry privacy-scrubbing reference architecture showing local pipeline spans and Google ADK auto-spans sharing one unified trace_id, passing through Defense-in-Depth Privacy Scrubbing layers A, B, and C, and exporting locally to JSONL audit traces and Google Perfetto three-swimlane flamegraph files with zero PII leaks.](https://raw.githubusercontent.com/wongcyrus/video-pii-redactor/main/docs/assets/otel_privacy_scrub_architecture.png?v=2)](https://raw.githubusercontent.com/wongcyrus/video-pii-redactor/main/docs/assets/otel_privacy_scrub_architecture.png?v=2)
<figcaption>Figure 1: Three-layer privacy-scrubbing architecture between instrumented local/ADK spans and offline JSONL / Perfetto exporters. (Click image for full resolution.)</figcaption>

> [!IMPORTANT]
> The trace exporters never send telemetry over the network. Even the optional visual viewer (`https://ui.perfetto.dev`) loads `.perfetto.json` **100% client-side in your browser**—no file is uploaded to a server.

***

## Unifying Local Pipeline Spans with Google ADK Auto-Spans <a name="unified-tracing"></a>

Google ADK automatically emits its own OpenTelemetry spans (`invoke_workflow`, `invoke_agent`, `generate_content`). To keep those nested under the exact frame and batch that triggered them, `LlmPiiGuard._ask()` propagates the active OpenTelemetry context into the guard's thread/`asyncio` event loop inside `llm_guard.batch`.

The result is a **single unified `trace_id`** linking every local stage to every Gemma 4 inference call—while skipping unchanged static frames entirely so you never drown the trace in `1,124` empty spans:

[![Unified OpenTelemetry single-trace hierarchy diagram showing root span video_pii_redact.run branching into preflight.init, frames.process (skipping 1,124 static frames with zero spans and emitting 283 ocr.frame spans containing ocr.infer, presidio.analyze, and llm_guard.batch nesting Google ADK invoke_workflow, invoke_agent, and generate_content spans), intervals.merge, ffmpeg.render, and audit_report.write—all passing through PrivacyScrubSpanProcessor before exporting local JSONL and Perfetto files with zero PII.](https://raw.githubusercontent.com/wongcyrus/video-pii-redactor/main/docs/assets/unified_trace_tree_part3.png?v=2)](https://raw.githubusercontent.com/wongcyrus/video-pii-redactor/main/docs/assets/unified_trace_tree_part3.png?v=2)
<figcaption>Figure 2: Unified single-<code>trace_id</code> hierarchy nesting Google ADK auto-spans inside <code>llm_guard.batch</code> across 1,683 scrubbed spans. (Click image for full resolution.)</figcaption>

Notice the two-way diagnostic richness on every non-static `ocr.frame` span:

- **`ocr.frame`:** records `frame_idx`, `timestamp_sec`, `ocr_lines`, `token_count`, `ocr_ms`, `presidio_ms`, `llm_guard_ms`, `total_lines`, `cache_hits`, `uncached_lines`, and `detections`—even when `uncached_lines == 0` so you can plot the Gemma 4 cache warm-up curve accurately.
- **`llm_guard.batch`:** records `frame_idx`, `total_lines`, `cache_hits`, `uncached_lines`, `batch_size`, `spans_found`, `unparsed_lines`, `duration_ms`, `unique_lines_checked`, `model`, and `runtime`.

***

## Client-Side Flamegraphs with Google Perfetto <a name="perfetto-export"></a>

JSONL is ideal for Python scripts and automated privacy checks in CI, but humans spot bottlenecks fastest in a timeline waterfall. `redact_video_pii.py` therefore includes a built-in `PerfettoSpanExporter` alongside `JsonlSpanExporter`:

| Flag | Values / Default | Behavior |
| :--- | :--- | :--- |
| `--trace` | `false` *(default)* | Enables local privacy-safe OpenTelemetry tracing |
| `--trace-format` | `jsonl` \| `perfetto` \| `both` *(default `both`)* | Writes `.jsonl`, `.perfetto.json`, or both |
| `--trace-output` | `<output_stem>_redaction_trace.jsonl` *(implies `--trace`)* | Custom output path; automatically derives sibling `.perfetto.json` / `.jsonl` when `--trace-format both` |

`PerfettoSpanExporter` writes standard Chrome Trace Event JSON (`{"traceEvents": [...], "displayTimeUnit": "ms"}`) with metadata (`ph: "M"`) events defining readable swimlanes:

- **`tid=1` — `01 Pipeline Stages`:** `video_pii_redact.run`, `preflight.init`, `frames.process`, `intervals.merge`, `ffmpeg.render`, `audit_report.write`
- **`tid=2` — `02 OCR & Presidio`:** `ocr.frame`, `ocr.infer`, `presidio.analyze`
- **`tid=3` — `03 Gemma 4 / Google ADK`:** `llm_guard.batch`, `invoke_workflow*`, `invoke_agent*`, `generate_content*`, `call_llm*`
- **`tid=4` — `04 Other`:** fallback lane for any additional spans

Each span is exported as a `ph: "X"` complete event with microsecond `ts` offset relative to the earliest span start time and `dur = max(1, (end_ns - start_ns) // 1000)`, carrying the exact same scrubbed attributes as the JSONL file. Just drag the `.perfetto.json` file straight onto `https://ui.perfetto.dev`.

***

## What Our Real 1080p60 Trace Revealed <a name="real-trace-findings"></a>

We ran `--llm-guard --trace --no-resume` on the same `23.45s` (`1,407` frames @ `1080p60`) recording on our **NVIDIA RTX A5000** (`2` OCR workers, `gemma-4-E2B-it` on `litert-lm (gpu)`, `h264_nvenc`).

- **Tracing overhead was negligible:** **`383.49s` (`6m 24s`)** traced vs. **`387.08s` (`6m 27s`)** untraced.
- **Trace artifact size:** `788,686 B` `.jsonl` (`1,683` spans) and `749,909 B` `.perfetto.json` (`1,688` `traceEvents`: `5` `M` metadata + `1,683` `X` spans).
- **Swimlane breakdown:** `01 Pipeline Stages`: `6` | `02 OCR & Presidio`: `849` | `03 Gemma 4 / Google ADK`: `828` | unified `trace_id` across every span.

### Stage Latency Breakdown (`ms`)

| Span | Count | Sum (ms) | Mean (ms) | p50 (ms) | p95 (ms) | Max (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `video_pii_redact.run` | 1 | `381,247.72` | `381,247.72` | `381,247.72` | `381,247.72` | `381,247.72` |
| `frames.process` | 1 | `372,863.09` | `372,863.09` | `372,863.09` | `372,863.09` | `372,863.09` |
| `ocr.frame` | 283 | `348,025.48` | `1,229.77` | `1,398.73` | `2,392.73` | `4,428.39` |
| `llm_guard.batch` | 207 | `332,994.86` | `1,608.67` | `1,526.56` | `2,303.99` | `3,195.03` |
| `invoke_workflow pii_guard` | 207 | `332,660.64` | `1,607.06` | `1,518.27` | `2,303.04` | `3,195.03` |
| `invoke_agent pii_guard` | 207 | `332,488.49` | `1,606.22` | `1,518.27` | `2,302.69` | `3,193.02` |
| `generate_content model.litertlm` | 207 | `332,313.76` | `1,605.38` | `1,516.26` | `2,301.34` | `3,192.44` |
| `ocr.infer` | 283 | `104,551.06` | `369.44` | `332.30` | `469.24` | `4,213.24` |
| `presidio.analyze` | 283 | `14,862.04` | `52.52` | `53.63` | `70.69` | `212.89` |
| `preflight.init` | 1 | `4,149.95` | `4,149.95` | `4,149.95` | `4,149.95` | `4,149.95` |
| `ffmpeg.render` | 1 | `3,895.96` | `3,895.96` | `3,895.96` | `3,895.96` | `3,895.96` |
| `intervals.merge` | 1 | `88.21` | `88.21` | `88.21` | `88.21` | `88.21` |
| `audit_report.write` | 1 | `1.55` | `1.55` | `1.55` | `1.55` | `1.55` |

Three insights jumped off the flamegraph immediately:

1. **Gemma 4 E2B is `87.3%` of total wall clock** (`333.0s / 381.2s`). FFmpeg NVENC rendering is just `3.90s` (`1.0%`), Presidio averages `52.5 ms/frame`, and `intervals.merge` collapses `11,764` raw detections into `394` segments (dropping `91` flicker boxes) in `88.2 ms`.
2. **Google ADK overhead is practically zero (`0.2%`):** Going from `llm_guard.batch` (`1,608.67 ms`) through `invoke_workflow` (`1,607.06 ms`), `invoke_agent` (`1,606.22 ms`), down to `generate_content model.litertlm` (`1,605.38 ms`) costs only **`~3.3 ms/batch`**. Fully **`99.8%`** of the time is actual LiteRT-LM GPU inference.
3. **A concrete `~2.8×` speedup opportunity surfaced instantly:** Those `1,191` unique uncached lines ran inside **`207` small per-frame batches** (averaging **`5.75` lines/batch** at **`1.61s`** per call). Accumulating uncached lines across frames to fill `batch_size=16` cuts the call count from `207` to **`75` calls** (`ceil(1191 / 16)`), projecting roughly a **`~2.8×` speedup** on the Gemma pass.

### Gemma 4 Cache Warm-Up Across Scene Transitions

Because `ocr.frame` records `uncached_lines`, `cache_hits`, and `llm_guard_ms` even on frames that hit 100% cache, we can see exactly how each window transition drives LLM work:

| Scene Window | OCR Frames | Total Lines | Uncached | Cache Hits | Hit Rate | Guard Sum (ms) | Mean (ms) | Max (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0.0–6.0s` Chrome #1 | 45 | 995 | 84 | 910 | **91.5%** | `32,935.0` | `731.9` | `3,000.0` |
| `6.0–9.0s` Outlook #1 | 69 | 1,348 | 454 | 875 | **64.9%** | `114,473.0` | `1,659.0` | `4,359.0` |
| `9.0–19.0s` Chrome #2 | 52 | 1,184 | 271 | 910 | **76.9%** | `53,137.0` | `1,021.9` | `3,187.0` |
| `19.0–22.0s` Outlook #2 | 86 | 1,836 | 355 | 1,464 | **79.7%** | `108,264.0` | `1,258.9` | `2,328.0` |
| `22.0–23.5s` Chrome #3 | 31 | 717 | 27 | 687 | **95.8%** | `24,093.0` | `777.2` | `1,703.0` |

Across all `283` OCR frames, the in-memory cache absorbed **`4,846` line lookups (`80.3%` overall hit rate)**—and **`76` OCR frames (`26.9%`) needed `0.0 ms` of LLM inference**. Notice how returning to Chrome at `22.0–23.5s` jumped straight to **`95.8%`** cache hits.

[![Perfetto bottleneck analysis and Gemma 4 cache warm-up dashboard showing real 1080p60 RTX A5000 trace data: Gemma 4 LiteRT-LM taking 333.0s (87.3% of wall clock), RapidOCR CUDA 104.6s cumulative, Presidio 14.9s, FFmpeg NVENC 3.90s, Google ADK wrapper overhead of only ~3.3 ms per batch (0.2%), the ~2.8x batching speedup opportunity (207 to 75 calls), and scene-by-scene cache hit rates rising from 64.9% in Outlook #1 to 95.8% in Chrome #3.](https://raw.githubusercontent.com/wongcyrus/video-pii-redactor/main/docs/assets/perfetto_waterfall_real_run.png?v=2)](https://raw.githubusercontent.com/wongcyrus/video-pii-redactor/main/docs/assets/perfetto_waterfall_real_run.png?v=2)
<figcaption>Figure 3: Real traced 1080p60 telemetry from 1,683 OpenTelemetry spans (80.3% overall Gemma 4 line cache hit rate, 0 raw PII leaks). (Click image for full resolution.)</figcaption>

> [!TIP]
> You can inspect the exact same breakdown interactively: pass `--trace` locally, then open the generated `<name>_redaction_trace.perfetto.json` in `https://ui.perfetto.dev` to zoom straight into the `03 Gemma 4 / Google ADK` swimlane.

***

## Privacy Audit Proof <a name="privacy-audit"></a>

Before sharing or analyzing any trace, we ran an automated privacy scan across **both** `.jsonl` and `.perfetto.json` outputs:

- **Raw PII strings** (names, email local parts/domains, phone numbers): **`0` leaks**
- **Local user/home paths** (`C:\Users\`, `C:/Users/`, `/Users/`, `/home/`): **`0` leaks** (`input_file` and `output_file` recorded basenames only)
- **Scrubbed attribute/args keys** (`prompt`, `completion`, `content`, `request`, `response`, `ocr_text`, `gen_ai.prompt*`, `gcp.vertex.agent.llm_*`): **`0` occurrences**

> [!NOTE]
> Even during automated unit tests with poisoned span attributes (`prompt`, `gen_ai.prompt.0.content`, `gcp.vertex.agent.llm_request`, `ocr_text`, `http.response.body`, `error.message`) and a fake Windows path `C:\Users\alice\Videos\demo.mp4`, `PrivacyScrubSpanProcessor` dropped every unsafe key and scrubbed the path down to `demo.mp4` while preserving all numeric counters.

***

## Quick Start (Windows PowerShell) <a name="quick-start"></a>

```powershell
# Generate BOTH JSONL and Google Perfetto trace files (default: --trace-format both)
.\.venv\Scripts\python.exe redact_video_pii.py .\demo_recording.mp4 --no-person --llm-guard --trace

# Or export ONLY the Perfetto flamegraph file for https://ui.perfetto.dev
.\.venv\Scripts\python.exe redact_video_pii.py .\demo_recording.mp4 --no-person --llm-guard --trace --trace-format perfetto

# Custom output path (when --trace-format both, derives the sibling .jsonl or .perfetto.json automatically)
.\.venv\Scripts\python.exe redact_video_pii.py .\demo_recording.mp4 --trace --trace-output .\traces\run1.perfetto.json
```

***

## Series Wrap-Up & Try It Yourself <a name="closing-cta"></a>

Across three posts, we went from a simple offline screen-recording redactor to a **five-layer, observable, privacy-first local AI pipeline**:

1. **[Part 1](https://dev.to/gde/privacy-first-video-pii-redaction-with-google-antigravity-and-gemini-5fa3):** 100% local edge redaction orchestrated by **Google Antigravity Skills** and verified with **Gemini** multimodal `read_file`.
2. **[Part 2](https://dev.to/gde/hardening-video-pii-redaction-with-gemma-4-google-adk-and-litert-lm-33f8):** Hardened post-OCR detection plus an in-process **Gemma 4 E2B** guard built on **Google ADK** + **LiteRT-LM**.
3. **Part 3 (this post):** Defense-in-depth **OpenTelemetry** tracing and client-side **Google Perfetto** flamegraphs—proving `0.2%` ADK overhead, `80.3%` line caching, a `~2.8×` cross-frame batching win, and `0` PII leaks.
4. **[Part 4](https://dev.to/gde/zero-egress-multimodal-video-pii-redaction-with-gemma-4-e2b-on-litert-lm-3gdh):** One local **Gemma 4 E2B** model across text, native audio, and vision QA on **LiteRT-LM**—plus the 333-µs FFmpeg bug it caught offline and `960×540` Dirty-ROI GPU NVDEC acceleration.

All source code, `.agents/skills/video-pii-redactor/SKILL.md`, and `llm_guard_prompt.example.txt` are available at **[wongcyrus/video-pii-redactor](https://github.com/wongcyrus/video-pii-redactor)**. Give `--trace` a try on your own recordings, drop the `.perfetto.json` into `ui.perfetto.dev`, and see what your local AI pipeline is *really* spending time on—without leaking a single character of sensitive data.
