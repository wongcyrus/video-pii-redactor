---
title: "Zero-Egress Multimodal Video PII Redaction with Gemma 4 E2B on LiteRT-LM"
published: true
description: "One local 2.3 GB Gemma 4 E2B model serving text, native audio, and vision QA on LiteRT-LM—plus the 333-µs FFmpeg bug it caught offline."
tags: google, gemma, ai, privacy
series: "Privacy-First Video PII Redaction"
cover_image: https://raw.githubusercontent.com/wongcyrus/video-pii-redactor/main/docs/assets/cover_devto_4.png
---

This is **Part 4** of our **Privacy-First Video PII Redaction** series:

- [Part 1: Privacy-First Video PII Redaction with Google Antigravity and Gemini](https://dev.to/gde/privacy-first-video-pii-redaction-with-google-antigravity-and-gemini-5fa3)
- [Part 2: Hardening Video PII Redaction with Gemma 4, Google ADK, and LiteRT-LM](https://dev.to/gde/hardening-video-pii-redaction-with-gemma-4-google-adk-and-litert-lm-33f8)
- [Part 3: Privacy-Safe Observability for Local AI with OpenTelemetry, Google ADK, and Perfetto](https://dev.to/gde/privacy-safe-observability-for-local-ai-with-opentelemetry-google-adk-and-perfetto-3ao)
- **Part 4 (this post):** Zero-Egress Multimodal Video PII Redaction with Gemma 4 E2B on LiteRT-LM
- [Part 5: Scaling Local Google ADK Multi-Agent Video Pipelines](https://dev.to/gde/scaling-local-google-adk-multi-agent-video-pipelines-live-adk-web-streaming-gpu-vram-eviction--2ii7)

## Table of Contents

- [Why We Built Offline Multimodal Verification](#why-offline-qa)
- [One Edge Model, Three Modalities (`gemma-4-E2B-it`)](#three-modalities)
- [The 333-Microsecond FFmpeg Bug Caught Offline](#ffmpeg-333us-bug)
- [Pass 1 Upgrade: PP-OCRv5, 16 PII Categories & Real Before → After Sample](#pass1-upgrade)
- [Hardening Static-Frame Reuse & 6.1× GPU NVDEC Speedup](#tile-roi-nvdec)
- [Zero-Guesswork Google Antigravity Agent Skill](#zero-guesswork-skill)
- [Zero-Mock Sample-Image & Sample-Audio E2E Tests (63/63)](#zero-mock-tests)
- [Real Production Runs & Honest Trade-Offs](#production-runs)
- [Try It Yourself](#closing-cta)

***

## Why We Built Offline Multimodal Verification <a name="why-offline-qa"></a>

A sharp critique from reader **Taha Zemmouri** on Part 1 pointed out the remaining tension in our architecture:

> *"If you still upload `<name>_redacted.mp4` to Gemini for final verification, and Pass 1 missed a frame, you just sent unredacted PII to the cloud."*

Fair catch. Our first attempt (`1d549dc`) tried a local post-render leak gate (`--verify-output`) that simply re-ran the **exact same OCR + Presidio engine** over the rendered video and exited `2` if anything remained.

We reverted it (`9855eaa`). Running the same detector twice catches **zero** systemic blind spots—if RapidOCR missed a stylized name, clipped text, or a blurred transition in Pass 1, re-running RapidOCR in Pass 2 misses it again while doubling runtime.

What you actually need for independent local QA is a **different modality and model family**—an on-device **vision-language model** that *looks at pixels*, paired with native audio understanding so spoken PII doesn't bypass visual masking either.

***

## One Edge Model, Three Modalities (`gemma-4-E2B-it`) <a name="three-modalities"></a>

Instead of juggling separate Whisper, BERT, and vision containers, we use **one local `2.3 GB` `gemma-4-E2B-it.litertlm` file** on **Google LiteRT-LM**, orchestrated uniformly across all three modalities through a single generalized **Google ADK** multimodal adapter (`_LiteRtMultimodalAdkRunner` subclassing `BaseLlm` + `LlmAgent` + `InMemoryRunner`):

1. **Text Guard (`--llm-guard`, agent `pii_guard`):** `LL_GUIDANCE` constrained JSON with thinking disabled. Runs at **`83.0 ms / unique line`** on an NVIDIA RTX A5000 (`0` unparsed lines across `5,756` lines in our 5m 13s run) and can only *add* `LLM_PII` boxes—never un-redact.
2. **Native Audio PII Redaction (`--redact-audio`, `--audio-redact-mode mute|bleep`, agent `audio_pii_guard`, `f26396f`):** Zero Whisper, zero intermediate transcript files. RMS voice-activity detection slices speech chunks and feeds raw `Content.AudioBytes` directly into Gemma 4 E2B via the ADK adapter at **`234–242 ms` per 3s chunk (`12.4×–12.8×` real-time)**. Binary-search boundary refinement isolates spoken PII spans for surgical FFmpeg `mute` or 1 kHz `bleep` filtering. Only timestamps and category labels are written to `audio_redaction` in the audit JSON.
3. **Local Vision QA (`--vlm-verify` / `--vlm-verify-only`, agent `vlm_verifier`, `c90a749`, `964978b`, `de89c76`):** Feeds rendered frames via `Content.ImageBytes` through the same ADK adapter. Holding a **12-turn reusable `litert_lm.Conversation`** inside the adapter preserved the exact **`360 ms/frame`** GPU speed (vs. **`1,547 ms/frame`** fresh conv = **`4.3×` faster**), passing `17/17` keyframes in `13s` inference. Commit `de89c76` locked outputs to a strict `LL_GUIDANCE` JSON `enum` (initially 5 core categories, then expanded in `46a08b8` to all **13 always-on categories** plus optional `face` when `--redact-faces` is set) so the model cannot hallucinate bogus warnings like `"logo"` or `"url"`.

Because all three modalities share the ADK runner and propagate active OpenTelemetry context, enabling `--trace` automatically emits scrubbed **`vlm.frame`**, **`audio.chunk`**, **`audio.refine`**, and **`llm_guard.batch`** parent spans nesting Google ADK's **`invoke_workflow` → `invoke_agent` → `generate_content gemma-4-E2B-it`** spans directly onto Perfetto swimlane **`tid=3` (`03 Gemma 4 / Google ADK`)** — with `PrivacyScrubSpanProcessor` stripping `inline_data`, `image_bytes`, `audio_bytes`, `base64`, `transcript`, `iVBOR`/`UklGR` payloads, and raw `bytes` (**0 leaks** verified live across `69` spans on `tid=3`!).

[![Architecture diagram showing one local 2.3 GB gemma-4-E2B-it.litertlm model on Google LiteRT-LM orchestrated by a Unified Google ADK Adapter (BaseLlm, LlmAgent, InMemoryRunner, 12-turn reusable conversation) across all three offline modalities: Text Guard (pii_guard, 83.0 ms per line), Native Audio (audio_pii_guard, zero Whisper, 12.4x to 12.8x real-time), and Local Vision QA (vlm_verifier, 360 ms per frame, 17/17 passed in 13s), with scrubbed OpenTelemetry and Perfetto tid=3 child spans.](https://raw.githubusercontent.com/wongcyrus/video-pii-redactor/main/docs/assets/gemma4_trimodal_architecture_part4.png?v=2)](https://raw.githubusercontent.com/wongcyrus/video-pii-redactor/main/docs/assets/gemma4_trimodal_architecture_part4.png?v=2)
<figcaption>Figure 1: One 2.3 GB local Gemma 4 E2B model on Google LiteRT-LM orchestrated uniformly through Google ADK across text, native audio, and vision QA with scrubbed Perfetto <code>tid=3</code> tracing. (Click image for full resolution.)</figcaption>

***

## The 333-Microsecond FFmpeg Bug Caught Offline <a name="ffmpeg-333us-bug"></a>

On its very first real run, Local Gemma 4 Vision immediately proved its worth by catching a bug **no human or text-only test had noticed** (`776a660`).

On a 60 FPS recording, frame `367` sits at `t = 367 / 60 = 6.116667s`. Previously, we rounded segment boundaries to 3 decimal places in FFmpeg's filtergraph:

```text
enable='between(t,6.117,6.133)'
```

Because `6.116667 < 6.117` by just **333 microseconds**, FFmpeg evaluated `between(...)` as **false** on frame `367`—leaving that single transition frame **`0.0%` masked** while frames `366` and `368` were solid black.

The fix (`776a660`) preserves 6-decimal timestamps in the report and applies a `0.5 ms` half-open tolerance inside `build_filtergraph_script()`:

```python
eps = 0.0005  # absorbs rounding & PTS float jitter up to 240 FPS
t0 = max(0.0, seg.t_start - eps)
t1 = (seg.t_end - eps) if (seg.t_end - seg.t_start) > (2.0 * eps) else (seg.t_end + eps)
enable = f"between(t,{t0:.6f},{t1:.6f})"
```

Result: frame `367` jumped from **`0.0%` to `100.0%` solid black** with zero bleed into neighboring frames and zero manual edits.

***

## Pass 1 Upgrade: PP-OCRv5, 16 PII Categories & Real Before → After Sample <a name="pass1-upgrade"></a>

Alongside offline multimodal QA, we upgraded Pass 1 across three commits:

- **RapidOCR v3+ (`PP-OCRv5`, `83ce873`):** Unified Traditional/Simplified Chinese + English ONNX models (`server` default on CUDA GPU, `mobile` on CPU) with `--ocr-model` override and automatic fallback to legacy `rapidocr-onnxruntime` (`PP-OCRv4`).
- **Disable Orientation Classifier (`5840859`):** Set `Global.use_cls=False` for desktop screen captures, cutting wasted classifier overhead on upright UI text.
- **Expanded PII & Visual Coverage (`46a08b8`):** Added Mod-11 validated `HKID`, `US_SSN`, `GOV_ID`, Luhn `CREDIT_CARD`, Mod-97 `IBAN_CODE`, `SECRET_KEY` (Google `AIza...`, AWS `AKIA...`, GitHub `ghp_`/`github_pat_`, OpenAI/Stripe `sk-...`, Slack `xox...`, JWT, `Bearer`, `.env` passwords), non-loopback `IP_ADDRESS`, `DATE_OF_BIRTH`, `STREET_ADDRESS`, always-on `QR_CODE` (`cv2.QRCodeDetector`, disable with `--no-redact-qr`), plus optional `--redact-faces` (Haar cascade) and `--mute-audio` (`-an`).

Here is an actual output from `detect_pii_in_frame(..., redact_qr=True, redact_faces=True)` run against a **100% synthetic** desktop fixture combining a light-mode student/billing portal, a dark-mode `.env.local` terminal, a valid ISO Version-1 QR code, and our fictional `tests/fixtures/sample_face.png` portrait—**`21` boxes across `14` entity types**, while negative controls (`HKIIT`, `IT114105`, `Tue 12/22/2026 2:33 PM`, `127.0.0.1`, `PORT=8080`) remain crisp and readable:

[![Side-by-side real pipeline redaction comparison on 100% synthetic data: the left panel shows fake student portal PII, valid synthetic HKID and credit card, QR code, fictional webcam portrait, and dark-mode .env.local API keys; the right panel shows all 21 detected boxes across 14 entity types masked solid black while HKIIT, IT114105, Tue 12/22/2026 2:33 PM, 127.0.0.1, and PORT=8080 remain unredacted.](https://raw.githubusercontent.com/wongcyrus/video-pii-redactor/main/docs/assets/sample_redaction_before_after_part4.png?v=1)](https://raw.githubusercontent.com/wongcyrus/video-pii-redactor/main/docs/assets/sample_redaction_before_after_part4.png?v=1)
<figcaption>Figure 2: Actual local pipeline output (<code>detect_pii_in_frame</code>) on a 100% synthetic mixed light-mode portal + dark-mode IDE fixture. Zero real PII. (Click image for full resolution.)</figcaption>

### Privacy-Safe CLI & Audit Report Snippet

```powershell
# Full offline multimodal run (Pass 1 + text guard + native audio + standalone VLM QA)
.\.venv\Scripts\python.exe redact_video_pii.py .\demo_recording.mp4 --ocr-model server --sample --sample-fps 2.0 --llm-guard --redact-audio
.\.venv\Scripts\python.exe redact_video_pii.py .\demo_recording_redacted.mp4 --vlm-verify-only --vlm-verify-mode keyframes
```

Both `audio_redaction` and `vlm_verification` log **zero raw transcripts and zero raw PII strings**:

```json
{
  "audio_redaction": {
    "model": "gemma-4-E2B-it",
    "runtime": "litert-lm (gpu/gpu)",
    "mode": "mute",
    "chunks_checked": 107,
    "total_audio_sec": 312.6187,
    "flagged_segments": []
  },
  "vlm_verification": {
    "model": "gemma-4-E2B-it",
    "runtime": "litert-lm (gpu/gpu)",
    "mode": "keyframes",
    "sample_fps": null,
    "frames_checked": 112,
    "total_frames": 18758,
    "passed": true,
    "flagged_frames": []
  }
}
```

***

## Hardening Static-Frame Reuse & 6.1× GPU NVDEC Speedup <a name="tile-roi-nvdec"></a>

The older `320×180` grayscale global diff could miss subtle colored text edits on large static dashboards. Commit `60b0eba` replaced it with **`--static-mode tile`**:

- Compares consecutive **`960×540` BGR** frames across an **`8×6` tile grid** using max-channel absdiff so colored text never loses contrast against neutral backgrounds.
- Routes frames where only `<= 35%` of tiles changed into **Dirty-ROI partial OCR** (averaging **`12–14%`** of frame area on real captures) instead of full-frame OCR.
- Adds **retroactive static-run backfill** on periodic `--static-refresh-frames` checks and **1-frame motion/flicker gap bridging** between matching boxes.

Next, commit `5d7f116` replaced `np.max(diff, axis=2)` with SIMD OpenCV `cv2.max` + vectorized `cv2.threshold` / `reshape().sum()` and added an automatic **FFmpeg CUDA NVDEC + `scale_cuda`** frame streamer (seamlessly falling back to CPU `VideoCapture` when `--no-gpu` is set or CUDA decode is unavailable). On our `1,407`-frame test clip, the 1-pass exact static scan dropped from **`17.4s` (CPU)** → **`6.4s` (SIMD CPU, `2.7×`)** → **`4.3s` (GPU NVDEC, `4.0×` faster full scan; `6.1×` faster per-frame from `12.22 ms/frame` → `1.99 ms/frame` cached)**!

[![Two-panel engineering diagram: Top panel illustrates the 333-microsecond FFmpeg dead-box bug on 60 FPS frame 367 (6.116667s) where old 3-decimal between(t,6.117,6.133) left 0.0% coverage versus fixed 0.5 ms half-open between(t,6.116200,6.132800) yielding 100.0% solid black; Bottom panel illustrates the 960x540 BGR 8x6 Dirty-ROI tile grid (avg 12-14% area) and pre-scan speedups from 17.4s CPU to 6.4s SIMD CPU to 4.3s GPU NVDEC (4.0x full scan; 6.1x per-frame decode+diff).](https://raw.githubusercontent.com/wongcyrus/video-pii-redactor/main/docs/assets/ffmpeg_333us_bug_and_tile_roi_part4.png?v=1)](https://raw.githubusercontent.com/wongcyrus/video-pii-redactor/main/docs/assets/ffmpeg_333us_bug_and_tile_roi_part4.png?v=1)
<figcaption>Figure 3: Top — fixing the 333-µs FFmpeg rounding gap on 60 FPS frames. Bottom — 960×540 BGR 8×6 Dirty-ROI grid and GPU NVDEC pre-scan speedup. (Click image for full resolution.)</figcaption>

***

## Zero-Guesswork Google Antigravity Agent Skill <a name="zero-guesswork-skill"></a>

We hardened `.agents/skills/video-pii-redactor/SKILL.md` across nine commits (`964978b`, `ced7be0`, `78f2168`, `8e95eae`, `49f5c97`, `6726bc8`, `fb522b9`, `56f8a92`, `e6da7a4`) so the agent never guesses hardware speeds, stalls mid-flow, or asks redundant setup questions:

- **Automatic Pre-Steps (`56f8a92`):** Immediately runs the cached per-machine hardware benchmark (**`0` frames decoded** on hit) and GPU NVDEC `--scan-static` (`4.3s` on our `1,407`-frame test clip) automatically before asking the user anything.
- **1-Click Default Mode vs. Custom Mode (`e6da7a4`):** Offers a single recommended **Default Mode** click that runs Phase 1 + Phase 2 end-to-end with optimal benchmarked flags and computed ETAs, alongside **Custom Mode** for manual model/sampling overrides.
- **Continuous Progression Rule (`fb522b9`):** Enforces uninterrupted step-by-step progression across Phase 1 and Phase 2 without dropping into idle waiting prompts.
- **Strict Benchmark-Before-Pick & Step 4 VLM Pre-Step (`ced7be0`, `49f5c97`, `6726bc8`, `56f8a92`):** Every option displays a real **computed ETA**, unavailable models are omitted automatically, and Phase 2 runs **Step 4** (Automatic VLM Pre-Step: `--benchmark --benchmark-models "vlm"`) *before* **Step 5** (Custom Mode verifier selection: Local Gemma 4 Vision vs. Gemini `read_file`) and **Step 6** (standalone `--vlm-verify-only`).

For the deep dive into the `adk_redactor/` live `adk web` streaming package and GPU systems engineering behind Default Mode, see **[Part 5: Scaling Local Google ADK Multi-Agent Video Pipelines](https://dev.to/gde/scaling-local-google-adk-multi-agent-video-pipelines-live-adk-web-streaming-gpu-vram-eviction--2ii7)**.

[![Flowchart of the Zero-Guesswork Two-Phase Google Antigravity Skill showing Step 1 automatic pre-steps (--benchmark --scan-static), Step 2 1-Click Default Mode vs Custom Mode, Step 3 redaction pass, Step 4 automatic VLM pre-step benchmark, Step 5 Custom Mode verifier selection, and Step 6 standalone --vlm-verify-only.](https://raw.githubusercontent.com/wongcyrus/video-pii-redactor/main/docs/assets/zero_guesswork_skill_flow_part4.png?v=2)](https://raw.githubusercontent.com/wongcyrus/video-pii-redactor/main/docs/assets/zero_guesswork_skill_flow_part4.png?v=2)
<figcaption>Figure 4: Two-phase Zero-Guesswork workflow in <code>.agents/skills/video-pii-redactor/SKILL.md</code> with automatic pre-steps and 1-click Default Mode. (Click image for full resolution.)</figcaption>

***

## Zero-Mock Sample-Image & Sample-Audio E2E Tests (63/63) <a name="zero-mock-tests"></a>

Instead of mocking OCR or audio responses, our test suite runs the **real** `RapidOCR v5-mobile`, Presidio, `cv2.QRCodeDetector`, Haar cascade, **Google ADK** + `litert-lm` + `gemma-4-E2B-it` native audio, and FFmpeg pipeline end-to-end on synthetic fixtures (`100%` fake data):

```powershell
.\.venv\Scripts\python.exe -W default -m unittest discover -s tests -v
# Ran 63 tests in 23.966s — OK (0 skips, 0 repo warnings)
```

*(As covered in [Part 5](https://dev.to/gde/scaling-local-google-adk-multi-agent-video-pipelines-live-adk-web-streaming-gpu-vram-eviction--2ii7), the expanded suite also covers ADK multi-agent orchestration, `_ManagedRapidOcrPool` VRAM eviction, and two-stage deferred bulk `LlmPiiGuard` execution.)*

Our test suite also includes `test_vlm_and_audio_use_adk_with_conv_reuse_and_scrubbed_traces`, confirming 12-turn conversation reuse across 14 frames (`2` conversations created/closed), real nested ADK `invoke_agent` / `generate_content` spans on Perfetto `tid=3`, and zero PNG (`iVBOR`), WAV (`UklGR`), `inline_data`, `image_bytes`, or `audio_bytes` leakage in either `.jsonl` or `.perfetto.json`.

Our newest test (`TestDarkModeIdeSecretsEndToEnd.test_dark_mode_ide_api_keys_and_secrets_redaction`) renders a `1600×1000` dark-mode VS Code `.env.local` + bash terminal image (`#1e1e1e` / `#252526`, Consolas) covering Google `AIza...`, AWS `AKIA...`, GitHub `ghp_` & `github_pat_`, OpenAI/Stripe `sk-proj-...`, Slack `xoxb-...`, JWT, `Bearer`, `DB_PASSWORD=...`, and `192.168.42.19`, plus 6 negative controls (`127.0.0.1`, `0.0.0.0`, `NODE_ENV=production`, `PORT=8080`, `IT114105`, `HKIIT`).

Testing real dark-mode pixels immediately caught **two genuine bugs before shipping**:

1. **Consolas dark-mode Slack token misread:** RapidOCR `v5-mobile` read `xoxb-...` as **`Xoxb-...`** (uppercase `X`). Broadening the `slack_token` prefix to `[xX][oO0][xX][baprs]-` closed the miss cleanly.
2. **IPv4 addresses flagged as `PHONE_NUMBER`:** Presidio's built-in `PhoneRecognizer` flagged `'127.0.0.1 0.0.0.0'` and `'192.168.42.19'` as `PHONE_NUMBER` (score `0.4`), bypassing our `_LOOPBACK_IPS` filter. Adding an `_IPV4_RE` guard inside `_analyze_ocr_lines()` fixed both the false positive on `127.0.0.1` and the mislabeling of `192.168.42.19`.

***

## Real Production Runs & Honest Trade-Offs <a name="production-runs"></a>

Both recordings below ran **100% offline** on a Windows 11 workstation with an **NVIDIA RTX A5000** (`PP-OCRv5 server` CUDA, `gemma-4-E2B-it` on `litert-lm (gpu)`):

| Metric | Short Clip (`23.45s` / `1,407` fr) | Production Clip (`5m 13s` / `18,758` fr) |
| :--- | :--- | :--- |
| **Pass 1 mode** | `--no-sample --static-mode tile` | `--sample --sample-fps 2.0` |
| **Frames routed** | `793` static · `463` dirty-ROI · `151` full (`1,092` backfilled, `3,221` bridged) | `654` sampled frames processed |
| **Output `.mp4` size** | **`6.74 MB`** (`7,062,384 B`) | **`74.21 MB`** (`77,819,374 B`, under 100 MB cap) |
| **Raw → merged segments** | `19,754` → **`691`** (`QR_CODE: 206`) | `11,221` → **`3,025`** (`HK_ROMANIZED_NAME: 482`, `ZH_PERSON: 106`, `VTC_STUDENT_ID: 1,144`, `QR_CODE: 6`) |
| **Text guard (`--llm-guard`)** | `1,869` lines · `319` spans · **`0` unparsed** | `5,756` lines · `902` spans · **`0` unparsed** |
| **Native audio (`--redact-audio`)** | `0` chunks (no speech detected) | **`107` chunks in `37s`** · `0` spoken PII leaks |
| **Total Pass 1 wall time** | **`8m 56s`** (`535.99s`, `3s` NVENC) | **`29m 29s`** (`1,768.56s`: `23m 59s` scan/OCR/guard + `37s` audio + `4m 37s` NVENC) |
| **Phase 2 Local VLM (`keyframes`)** | **`17/17 PASSED`** in **`22s`** (`13s` inference) | **`112/112 PASSED`** in **`2m 58s`** (`1m 44s` inference) |

### Honest Trade-Offs: Local 2B VLM vs. Cloud Gemini `read_file`

- **When Local Gemma 4 E2B wins:** Zero egress by construction, strict `LL_GUIDANCE` JSON enum, native audio without Whisper, fast reused-conversation throughput (`360 ms/frame`), and repeatable offline regression gates.
- **Where Cloud Gemini still wins:** A `2B` quantized edge model has lower visual reading acuity on tiny, dense, or heavily compressed text than frontier Gemini video inspection. On strict compliance workflows where **zero egress** is non-negotiable, stay 100% local (and inspect flagged frames manually). If organizational policy permits **Zero-Data-Retention (ZDR)** or regional EU/local data residency endpoints, pairing local Pass 1 + Local VLM with a frontier Gemini final check offers the strongest recall.

***

## Try It Yourself <a name="closing-cta"></a>

Every commit, test fixture, and `.agents/skills/video-pii-redactor/SKILL.md` workflow is live in **[wongcyrus/video-pii-redactor](https://github.com/wongcyrus/video-pii-redactor)**. Run `--benchmark` to measure your own machine's speeds, try `--redact-audio` and `--vlm-verify-only` on your next portal walkthrough, and keep raw PII strictly on your device.
