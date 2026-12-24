---
title: "Scaling Local Google ADK Multi-Agent Video Pipelines: Live adk web Streaming, GPU VRAM Eviction & Killing Micro-Batch Stalls"
published: true
description: "Turning a local Gemma 4 + RapidOCR redaction script into a live-streaming Google ADK multi-agent pipeline—and fixing a 98.4% WebGPU OOM crash and 33% GPU micro-batch stall."
tags: google, adk, gemma, ai
series: "Privacy-First Video PII Redaction"
cover_image: https://raw.githubusercontent.com/wongcyrus/video-pii-redactor/main/docs/assets/cover_devto_5.png?v=2
---

This is **Part 5** of our **Privacy-First Video PII Redaction** series:

- [Part 1: Privacy-First Video PII Redaction with Google Antigravity and Gemini](https://dev.to/gde/privacy-first-video-pii-redaction-with-google-antigravity-and-gemini-5fa3)
- [Part 2: Hardening Video PII Redaction with Gemma 4, Google ADK, and LiteRT-LM](https://dev.to/gde/hardening-video-pii-redaction-with-gemma-4-google-adk-and-litert-lm-33f8)
- [Part 3: Privacy-Safe Observability for Local AI with OpenTelemetry, Google ADK, and Perfetto](https://dev.to/gde/privacy-safe-observability-for-local-ai-with-opentelemetry-google-adk-and-perfetto-3ao)
- [Part 4: Zero-Egress Multimodal Video PII Redaction with Gemma 4 E2B on LiteRT-LM](https://dev.to/gde/zero-egress-multimodal-video-pii-redaction-with-gemma-4-e2b-on-litert-lm-3gdh)
- **Part 5 (this post):** Scaling Local Google ADK Multi-Agent Video Pipelines

## Table of Contents

- [From Single `LlmAgent` Wrapper to Multi-Agent ADK Package](#multi-agent-topology)
- [Live Browser Observability with `adk web` & Zero-Copy-Paste Launch](#adk-web-streaming)
- [GPU War Story #1: Fixing a 98.4% WebGPU OOM Crash](#vram-eviction)
- [GPU War Story #2: Killing the 33% GPU Micro-Batch Stall](#deferred-bulk-guard)
- [Agent Skill UX: From 6 Prompts to 1-Click Default Mode](#one-click-ux)
- [Automated Verification: Deterministic GPU/ADK Tests + Zero-Mock E2E (63/63)](#zero-mock-tests)
- [Try It Yourself](#closing-cta)

***

## From Single `LlmAgent` Wrapper to Multi-Agent ADK Package <a name="multi-agent-topology"></a>

Through Part 4, our CLI wrapped each local **Gemma 4 E2B** call (`pii_guard`, `audio_pii_guard`, `vlm_verifier`) inside its own **Google ADK** `BaseLlm` adapter. That worked, but orchestration itself still lived in a single procedural Python function.

Commit `67a99f2` promoted the full pipeline into an idiomatic ADK multi-agent package at `adk_redactor/agent.py` (exporting `root_agent` for `adk web` discovery with zero heavy model loads at import time):

- **`SequentialAgent` (`video_pii_redaction_workflow`):** Chains intake, multimodal scanning, rendering, and verification cleanly via shared `session.state`.
- **`IntakeConfigAgent` (`ab6fd5f`, `e348c69`):** Parses a chat prompt containing a local `.mp4` path and CLI flags, honors `--workers`, `--gpu/--no-gpu`, `--no-parallel-audio`, and applies cached optimal workers and parallel-audio verdicts automatically.
- **`ParallelAgent` (`multimodal_scan_stage`):** Runs **`VideoOcrGuardAgent || AudioPiiAgent`** concurrently when `--redact-audio` and parallel mode are enabled—measured at **`1.48×` faster** (`1,247 ms → 845 ms`, recommended automatically via `43c1b87`).
- **`FfmpegRenderAgent`:** Encodes the merged intervals via `h264_nvenc` (or `libx264` fallback) while streaming real encode percentages.
- **`LoopAgent` (`self_heal_verify_loop`, `--self-heal`):** Pairs **`VlmQaAgent` → `RedactionRefinerAgent`** (`rvp.refine_flagged_frames_and_rerender()` performs the `2.0×` high-sensitivity OCR + FFmpeg re-render on flagged frames only, while `refine_flagged_frames_tool` (`FunctionTool`) formats the summary dict: `frames_flagged`, `new_boxes_found`, `rerendered`) until `0` frames remain flagged or `max_iterations` is hit.
- **Shared Guardrail Callbacks & Evals:** Both text and multimodal ADK agents share `before_model_callback` and `after_model_callback` enforcing (1) strict offline-only model policy (blocking `http://`/`https://` URLs), (2) optional SHA-256 response cache short-circuit, and (3) privacy-safe JSON schema validation counters, alongside an ADK evaluation suite at `evals/pii_guard.evalset.json`.

[![Google ADK multi-agent topology diagram for adk_redactor/ showing SequentialAgent video_pii_redaction_workflow orchestrating IntakeConfigAgent, ParallelAgent multimodal_scan_stage (VideoOcrGuardAgent alongside AudioPiiAgent at 1.48x speedup), FfmpegRenderAgent, and LoopAgent self_heal_verify_loop (VlmQaAgent and RedactionRefinerAgent), plus shared model callbacks and evals/pii_guard.evalset.json.](https://raw.githubusercontent.com/wongcyrus/video-pii-redactor/main/docs/assets/adk_multiagent_topology_part5.png?v=1)](https://raw.githubusercontent.com/wongcyrus/video-pii-redactor/main/docs/assets/adk_multiagent_topology_part5.png?v=1)
<figcaption>Figure 1: Idiomatic Google ADK multi-agent topology exported by <code>adk_redactor/agent.py</code>. (Click image for full resolution.)</figcaption>

***

## Live Browser Observability with `adk web` & Zero-Copy-Paste Launch <a name="adk-web-streaming"></a>

Running a multi-minute local video job inside `adk web` (`http://127.0.0.1:8000`) feels broken if every agent buffers stdout until completion.

Commit `ab6fd5f` solved this with a non-blocking **`_run_with_live_events()`** helper backed by an `asyncio.Queue`: blocking worker threads emit `on_progress(payload)` dicts via `loop.call_soon_threadsafe(queue.put_nowait, ...)`, and the ADK agent immediately yields live `Event` messages into the browser UI for every OCR batch, `vram_scale` adjustment, deferred bulk `llm_guard` batch, audio chunk, and FFmpeg percentage tick.

And instead of asking users to copy-paste long commands into the `adk web` chat box, commit `4806f89` launches the session programmatically:

1. Start `adk web` locally on `http://127.0.0.1:8000` (with `.adk/` session state ignored in `.gitignore`, `7c5ac26`).
2. `POST /apps/adk_redactor/users/user/sessions` creates a fresh session ID.
3. `POST /run_sse` kicks off the pipeline immediately and returns a one-click deep-link straight to the live streaming session—zero manual copy-paste.

***

## GPU War Story #1: Fixing a 98.4% WebGPU OOM Crash <a name="vram-eviction"></a>

Adding parallel OCR worker sweeps (`636074f`) immediately uncovered a brutal Windows CUDA/WebGPU failure on our 24 GB **NVIDIA RTX A5000** (`352d2a0`).

With `PP-OCRv5 server` (`6,197 MiB` per worker!) running 4 workers alongside **Gemma 4 E2B**, VRAM hit **`24,176 / 24,564 MiB (98.4%)`**. Windows WDDM silently began paging GPU memory over PCIe—stretching a short clip to **`17m 27s`** before crashing with **`WebGPU device is lost`**.

Why didn't throttling `max_in_flight` save us? **Because each ONNX CUDA `RapidOCR` session stayed permanently pinned inside `threading.local()`.** Reducing active tasks never released a single megabyte of VRAM!

Commit `352d2a0` replaced `threading.local()` with **`_ManagedRapidOcrPool`**:

- **Explicit teardown (`_release_ocr_engine` + `gc.collect()`):** Drops session references and forces garbage collection whenever a worker shrinks or the OCR phase finishes.
- **`<= 75%` VRAM-capped benchmark sweep:** Prevents `--benchmark` from ever oversubscribing the GPU. That alone dropped the worker sweep from **`190.5s` → `66.8s` (`2.85×` faster)**—capping `PP-OCRv5 server` (`6,197 MiB/w`) at **`2w`** and letting `PP-OCRv5 mobile` (`1,582 MiB/w`) scale cleanly to **`6w`**.
- **`<= 80%` startup calibration & `>= 88%` mid-run eviction:** Samples real VRAM before launching workers and dynamically evicts an idle engine mid-run if usage spikes past `88%`.
- **Clean post-run release:** Leaves the RTX A5000 at **`643 / 24,564 MiB (2.6%)`** after completion.

***

## GPU War Story #2: Killing the 33% GPU Micro-Batch Stall <a name="deferred-bulk-guard"></a>

Once VRAM stopped crashing, live `adk web` telemetry exposed a second surprise: **GPU utilization hovered around `33%`**, and scrolling frames `291 → 302` took **`29.3s` (`~3s/frame`)**.

The culprit was architectural (`0022f99`): calling `LlmPiiGuard` **synchronously per frame** meant every scrolling frame fired tiny **1–3 line micro-batches** at Gemma 4 E2B—stalling all 6 OCR workers while waiting for LiteRT-LM!

Commit `0022f99` split Pass 1 into a **Two-Stage Deferred Bulk-Batched `LlmPiiGuard`**:

1. **Stage 1a — Pure Multi-Worker GPU OCR:** All `6` `PP-OCRv5 mobile` workers run unblocked, finishing OCR in **`55.6s`** (matching our `52s` benchmark ETA!) while recording OCR lines into `deferred_guard_frames`.
2. **Release 100% of OCR VRAM:** `ocr_pool.close()` tears down every ONNX session *before* loading Gemma 4 E2B.
3. **Stage 1b — Bulk 16-Line Packed Batches:** Deduplicates all OCR lines across the clip (`1,442` unique lines) and runs **`91` tightly packed 16-line batches** (`227` spans, **`0` unparsed**), followed by **`4.0s`** FFmpeg NVENC rendering.

End-to-end runtime dropped to **`4m 09s`**—**`4.2×` faster** than the `17m 27s` WDDM crash run and **`2.2×` faster** than our earlier `8m 56s` run (`536s / 249s = 2.15×`)—with **`19/19` offline Local VLM keyframes PASSED in `14s`**.

[![Two-panel GPU engineering war-story diagram: Top panel compares 98.4% VRAM OOM crash (24,176/24,564 MiB, WDDM paging 17m 27s, WebGPU device lost) before versus _ManagedRapidOcrPool (<=75% benchmark cap 2.85x faster, <=80% startup calibration, >=88% mid-run eviction, 643 MiB post-run) after; Bottom panel compares 33% GPU util synchronous 1-3 line micro-batches (29.3s per 10 frames) before versus Two-Stage Deferred Bulk Guard (55.6s pure 6w OCR, ocr_pool.close(), 91 packed 16-line batches, 4m 09s end-to-end) after.](https://raw.githubusercontent.com/wongcyrus/video-pii-redactor/main/docs/assets/vram_pool_and_deferred_guard_part5.png?v=1)](https://raw.githubusercontent.com/wongcyrus/video-pii-redactor/main/docs/assets/vram_pool_and_deferred_guard_part5.png?v=1)
<figcaption>Figure 2: Fixing both GPU bottlenecks — <code>_ManagedRapidOcrPool</code> VRAM eviction (top) and Two-Stage Deferred Bulk <code>LlmPiiGuard</code> (bottom). (Click image for full resolution.)</figcaption>

***

## Agent Skill UX: From 6 Prompts to 1-Click Default Mode <a name="one-click-ux"></a>

Systems engineering only feels great if the user experience stays effortless. Across three commits (`fb522b9`, `56f8a92`, `e6da7a4`), we compressed `.agents/skills/video-pii-redactor/SKILL.md` from **6 manual prompts down to 1 click**:

- **Automatic Pre-Steps (`56f8a92`):** The agent runs `--benchmark --scan-static` (`4.3s` GPU NVDEC) automatically before asking its very first question.
- **1-Click Default Mode vs. Custom Mode (`e6da7a4`):** Presents one recommended **Default Mode** button that executes Phase 1 (optimal cached workers, `--llm-guard`, `--redact-audio`) + programmatic `adk web` live launch + Phase 2 offline VLM Keyframes QA end-to-end, while keeping **Custom Mode** for manual tuning.
- **Continuous Progression Rule (`fb522b9`):** Prevents the agent from stalling mid-flow between phases.

[![Before versus After UX comparison diagram showing 6 manual prompts (manual benchmark choice, manual scan-static prompt, manual settings, copy-pasted adk web command, mid-flow stalls, manual VLM prompts) streamlined into 1-Click Default Mode autopilot (auto 4.3s pre-step, 1-click launch, programmatic /sessions and /run_sse live URL, Continuous Progression Rule, and automatic 19/19 offline VLM QA).](https://raw.githubusercontent.com/wongcyrus/video-pii-redactor/main/docs/assets/one_click_skill_evolution_part5.png?v=1)](https://raw.githubusercontent.com/wongcyrus/video-pii-redactor/main/docs/assets/one_click_skill_evolution_part5.png?v=1)
<figcaption>Figure 3: Evolution of the Google Antigravity Agent Skill from 6 manual prompts to 1-click Default Mode autopilot. (Click image for full resolution.)</figcaption>

***

## Automated Verification: Deterministic GPU/ADK Tests + Zero-Mock E2E (63/63) <a name="zero-mock-tests"></a>

Every new piece—live ADK event streaming, VRAM eviction, and deferred bulk batching—is covered by real automated tests alongside our zero-mock OCR, secret, QR, face, and native audio suites:

```powershell
.\.venv\Scripts\python.exe -W default -m unittest discover -s tests -v
# Ran 63 tests in 23.966s — OK (0 skips, 0 repo warnings)
```

Key additions across `tests/test_adk_workflow_and_eval.py` and `tests/test_recognizers_and_hardening.py`:

- **Live ADK Event Streaming:** Verifies `_run_with_live_events()` emits incremental `Event` objects before worker completion.
- **`_ManagedRapidOcrPool` Eviction:** Verifies clean engine teardown and `gc.collect()` on worker shrink and pool close.
- **Mid-Run `92%` VRAM Spike:** Simulates VRAM hitting `92%` (`>= 88%` threshold) and asserts dynamic eviction triggers without crashing.
- **Deferred Bulk Guard Sequencing:** Confirms Stage 1a finishes OCR and closes the pool *before* Stage 1b packs 16-line batches into `LlmPiiGuard`.

***

## Try It Yourself <a name="closing-cta"></a>

Explore the full `adk_redactor/` package, `evals/pii_guard.evalset.json`, `_ManagedRapidOcrPool`, and `.agents/skills/video-pii-redactor/SKILL.md` at **[wongcyrus/video-pii-redactor](https://github.com/wongcyrus/video-pii-redactor)**. Run `adk web` on your own machine to watch every stage stream live—while keeping raw pixels, audio, and PII strictly local.
