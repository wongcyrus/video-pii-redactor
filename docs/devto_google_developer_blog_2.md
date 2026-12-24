---
title: "Hardening Video PII Redaction with Gemma 4, Google ADK, and LiteRT-LM"
series: "Privacy-First Video PII Redaction"
published: true
description: "What leaked between OCR and Presidio, the post-OCR fixes, and real GPU benchmarks for an in-process Gemma 4 E2B guard built with Google ADK and LiteRT-LM."
tags: gemini, ai, python, privacy
cover_image: https://raw.githubusercontent.com/wongcyrus/video-pii-redactor/main/docs/assets/cover_devto_2.png
---

In [Part 1: Privacy-First Video PII Redaction with Google Antigravity and Gemini](https://dev.to/gde/privacy-first-video-pii-redaction-with-google-antigravity-and-gemini-5fa3), we built a 100% offline CLI (`redact_video_pii.py`) that redacts PII from screen recordings on local hardware, with Google Antigravity orchestrating the workflow and Gemini verifying the result.

Two reader questions in Part 1's comments pushed us to inspect the stage **between OCR and the recognizers** much more closely:

- *"What if a student ID lives inside one of those 410 URL-only segments?"*
- *"Did any real names or IDs slip through when watching the video back?"*

This post answers both directly: loosening our ID boundary so student IDs embedded inside URLs or usernames are tagged `["URL", "VTC_STUDENT_ID"]` (and therefore never dropped by a `URL`-only filter), closing four other post-OCR gaps, adding an in-process offline **Gemma 4 E2B** guard on Google's **LiteRT-LM** runtime orchestrated by **Google ADK**, and documenting the real leaks caught during Gemini `read_file` playback on an **NVIDIA RTX A5000** (`litert-lm (gpu)`).

## Table of Contents

- [The Short Answers](#short-answers)
- [Gap 1: OCR Noise Turns Emails into "URLs"](#gap-ocr-noise)
- [Gap 2: Presidio Ignores Case by Default](#gap-case)
- [Gap 3: Text That Appears in a Still Frame](#gap-static)
- [Gap 4: Fast Scrolling vs. the Flicker Filter](#gap-scroll)
- [Gap 5: Whole-Line Masks vs. Glyph-Weighted Slicing](#gap-boxes)
- [One More Guard: In-Process Gemma 4 with Google ADK + LiteRT-LM](#llm-guard)
- [Real Live GPU Benchmark (RTX A5000, `--llm-guard`)](#live-benchmark)
- [Known Limits & Hardening Fixes](#limits)
- [The Five-Layer Defense-in-Depth Model](#layers)
- [Try It & What's Next](#closing-cta)

***

## The Short Answers <a name="short-answers"></a>

**Student ID inside a URL.** The Part 1 audit filter only drops segments whose `entity_types` set is exactly `{"URL"}`, so any ID detected inside a URL survives. The actual bug was earlier: our own regex, `\b2\d{8}\b`, never matched `id_212345678` because `\b` does not fire between `_` and a digit. That was our pattern, not Presidio's.

**Did anything slip through?** Yes—more than expected once we fed noisy OCR output directly to our recognizers. Below are the five gaps, how we fixed them, and real before-and-after numbers from a live GPU run.

[![Before and after visual comparison across three real-world detection gaps using synthetic examples: Gap 1 damaged OCR emails like alex.chanOstu.example.edu rescued from URL-only filtering, Gap 2 static-frame local text updates caught by connected-component differencing, and Gap 3 whole-line masking replaced by glyph-weighted sub-line slicing that masks ALEX CHAN while keeping MOD-101 readable.](https://raw.githubusercontent.com/wongcyrus/video-pii-redactor/main/docs/assets/detection_hardening_before_after.png?v=2)](https://raw.githubusercontent.com/wongcyrus/video-pii-redactor/main/docs/assets/detection_hardening_before_after.png?v=2)
<figcaption>Figure 1: Three post-OCR detection gaps closed in Part 2 (synthetic examples only). (Click image for full resolution.)</figcaption>

***

## Gap 1: OCR Noise Turns Emails into "URLs" <a name="gap-ocr-noise"></a>

Microsoft Presidio's built-in recognizers expect clean text. OCR does not produce clean text. Feeding noisy OCR-style strings to the Part 1 recognizers produced this:

| OCR output (synthetic) | Presidio result (Part 1) | Part 1 URL-filter outcome |
| :--- | :--- | :--- |
| `alex.chan@example.edu.hk` | `EMAIL_ADDRESS` | Kept (redacted) |
| `alex.chan @ example.edu.hk` (stray spaces) | Only `URL` on `example.edu.hk` | **Dropped (leaked!)** |
| `alex.chan@stu,example.edu.hk` (`.` read as `,`) | Only `URL` on `example.edu.hk` | **Dropped (leaked!)** |
| `alex.chanOstu.example.edu.hk` (`@` read as `O`) | Only `URL` | **Dropped (leaked!)** |
| `alex.chan＠example.edu.hk` (full-width `＠`) | Only `URL` | **Dropped (leaked!)** |
| `localhost:8080`, `192.168.1.10:8000` | Nothing | Missed |

The third column is the dangerous part: Part 1 recommended dropping `URL`-only segments to restore readable browser bars. Any damaged email labelled `URL`-only would have been **un-redacted** by that filter.

The fix absorbs OCR noise between OCR and Presidio:

1. **Folds full-width characters** to ASCII one-for-one so character offsets still map cleanly back to OCR boxes.
2. **Adds OCR-tolerant recognizers** under standard entity types:
   - `OcrTolerantEmailRecognizer`: matches stray spaces and commas before subdomains or TLDs (`alex.chan@stu,example.edu.hk`, `alex.chan@stu. example.edu.hk`, `alex. chan@example.edu.hk`).
   - `OcrMisreadAtEmailRecognizer`: handles `@` misread as `O`, `Q`, `©`, or `®`. For `O`/`Q` misreads, it requires either structured local-part punctuation/digits or a known mail/edu domain suffix so camelCase hosts like `devOps.example.com` and `stackOverflow.com` stay `URL`-only instead of becoming false-positive emails.
   - `LocalAndSchemeUrlRecognizer`: catches `localhost`, RFC1918/loopback IPs (even with a trailing sentence period like `192.168.1.10.`), and IPv4 URLs with a `:port` or `/path`—without flagging bare software versions like `1.22.0.1`.
   - `HkPhoneRecognizer`: handles `(852)` country codes, compact 8-digit numbers with phone context, and labeled numbers like `Tel: 91234567` or `電話：9123 4567` directly at score `0.75`.
3. **Loosens the ID boundary** to digits only, allows optional leading `s`/`S` prefixes (matching `s2l2345678`), enforces case-sensitivity so lowercase `xx123456x` does not match masked `XX123456X`, and accepts 1–2 OCR-confusable characters:

```python
Pattern(name="vtc_student_id", regex=r"(?<!\d)2\d{8}(?!\d)", score=0.85),
Pattern(
    name="vtc_student_id_ocr_confusable",  # e.g., 2l2345678, 2O2345678, s2l2345678
    regex=r"(?<![A-Za-z0-9])[sS]?2(?=\d*[OolI]\d*[OolI]?\d*(?![A-Za-z0-9]))[\dOolI]{8}(?![A-Za-z0-9])",
    score=0.6,
),
```

RapidOCR also collapses spaces inside dense table cells, returning glued forms like `WONGSiuMing` or `LAMHoi Yee`. The Romanized name patterns now cover glued variants while guarding short IT-adjacent surnames (`NGModule`, `WANPort`, `LOGin`, `IP Address`).

***

## Gap 2: Presidio Ignores Case by Default <a name="gap-case"></a>

Part 1 stated that `HK_ROMANIZED_NAME` matched uppercase surnames with "no `(?i)` flag." That was actually a bug in our assumption: Presidio's `PatternRecognizer` enables `re.IGNORECASE` by default unless you override `global_regex_flags`. That caused common words matching surnames (`SO`, `MA`, `LEE`, `HONG`) to trigger on ordinary prose:

| Text | Before (Part 1) | After (Part 2) |
| :--- | :--- | :--- |
| `so much time left` | `HK_ROMANIZED_NAME` | — |
| `Hong Kong Institute` / `Hong-Kong Polytechnic` | `HK_ROMANIZED_NAME` | — |
| `Sun Microsystems is a company` | `HK_ROMANIZED_NAME` | — |
| `IP Address` / `Local IP` / `IPConfig` | `HK_ROMANIZED_NAME` | — |
| `CHAN Tai-man` | Only `CHAN Tai` boxed | Whole name |
| `CHAN, Tai Man` / `Tai Man CHAN` | Missed | Matched |

The fix passes explicit case-sensitive flags, tightens the second given-name match to require uppercase after whitespace (`(?:-[A-Za-z]|\s[A-Z])[a-z]{1,12}`) so trailing lowercase words like `"is"` in `"CHAN Tai is present"` are excluded, and handles double-space/hyphenated `"Hong Kong"` lookbehinds:

```python
PatternRecognizer(
    supported_entity="HK_ROMANIZED_NAME",
    patterns=hk_name_patterns,
    supported_language="en",
    global_regex_flags=re.DOTALL | re.MULTILINE,  # no IGNORECASE
)
```

Surnames that double as English words (`Sun`, `Law`, `So`, `IP`) require two given names in Title Case, keeping phrases like `Sun Microsystems`, `Law School`, and `IP Address` clean.

***

## Gap 3: Text That Appears in a Still Frame <a name="gap-static"></a>

Static-frame reuse made Part 1 fast by skipping OCR whenever a `320×180` thumbnail differed from the last OCR'd frame by a mean of less than `0.25`.

On a synthetic 1080p frame, however, a newly typed email changes that global mean by only **`0.07`**. An autocomplete dropdown, toast notification, or single-cell edit stayed below `0.25` and silently reused stale detections.

`_is_static_frame()` now adds a **text-shaped local change check** while still ignoring blinking carets and small mouse cursors:

```python
def _is_static_frame(prev_gray, curr_gray) -> bool:
    diff = cv2.absdiff(prev_gray, curr_gray)
    if float(np.mean(diff)) >= 0.25:              # global change
        return False
    mask = (diff >= 16).astype(np.uint8)          # local change
    if int(mask.sum()) >= 60:
        return False
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    for label in range(1, n):
        w, h = stats[label, cv2.CC_STAT_WIDTH], stats[label, cv2.CC_STAT_HEIGHT]
        if w >= 4 and w > h:                      # wide-and-flat = new text
            return False
    return True                                   # cursor/caret-sized changes only
```

On our live 23.45s clip (`1,407` frames), this check caught **`100` extra frames** with local text updates—moving skipped static frames from `1,224` (`87.0%`) to `1,124` (`79.9%`).

***

## Gap 4: Fast Scrolling vs. the Flicker Filter <a name="gap-scroll"></a>

Part 1 dropped any merged segment shorter than `2.5 / fps` seconds as OCR flicker. A line scrolling faster than the merge tolerance generates **one short box per frame**, so the old filter silently deleted all of them:

| Single line scrolling at | Frames covered (Part 1) | After (Part 2) |
| :--- | :---: | :---: |
| 4 px/frame | 12 / 12 | 12 / 12 |
| 12 px/frame | **0 / 12** | 12 / 12 |
| 17 px/frame | **0 / 12** | 12 / 12 |
| 60 px/frame | **0 / 12** | 12 / 12 |

`_drop_isolated_flicker()` now drops a short segment only when it is truly **isolated**—comparing against neighboring segments within `max_time_gap_sec = 0.10s` (up to 6 frames at 60 fps), using a `prefix_max_end` backward scan so long preceding segments are never skipped, excluding same-timestamp short pairs, and requiring spatial proximity (horizontal overlap or center distance `<= 250 px` on both axes) so unrelated opposite-corner hallucinations cannot keep each other alive.

***

## Gap 5: Whole-Line Masks vs. Glyph-Weighted Slicing <a name="gap-boxes"></a>

RapidOCR returns one bounding box per visual text line. Mapping a match to every overlapping OCR token therefore blacked out the entire line—explaining why `URL` and name boxes hid so much neighboring UI in Part 1.

Sub-line slicing now estimates `x` and `w` from per-glyph width weights and widens the slice by a safety margin to reduce the risk of under-redacting proportional fonts. On synthetic test frames, `Name: CHAN Tai-man   Course: MOD-101   Status: Present` keeps `Course: MOD-101` and `Status: Present` readable while covering `CHAN Tai-man`.

> [!NOTE]
> Whole-line masks occasionally gave accidental protection—hiding a missed name simply because a student ID appeared on the same line. Tighter boxes trade away that accident, which makes the next layer especially valuable.

***

## One More Guard: In-Process Gemma 4 with Google ADK + LiteRT-LM <a name="llm-guard"></a>

Patterns only catch what they have a pattern for. Passing `--llm-guard` adds a second local recall pass over OCR text using **Gemma 4 E2B** running **inside the CLI process** on **LiteRT-LM** (Google AI Edge), orchestrated by **Google ADK**—with no model server, no extra process, and no network traffic.

Because ADK talks to LiteRT-LM via a local server by default, `redact_video_pii.py` includes a lightweight `BaseLlm` adapter that invokes the engine directly:

[![In-process LlmPiiGuard flow diagram showing an OCR line normalized and length-checked (CJK >= 2, ASCII >= 3) entering an in-memory cache diamond: hits reuse cached spans in 0.0 ms, while misses batch up to 16 lines through the Google ADK LlmAgent, LiteRtLmLlm BaseLlm adapter, and LiteRT-LM engine with LL_GUIDANCE constrained JSON and thinking disabled (with a red dashed error-bisection retry loop incrementing unparsed_lines at size 1), then pass substring and word-boundary verification to produce strictly additive LLM_PII boxes.](https://raw.githubusercontent.com/wongcyrus/video-pii-redactor/main/docs/assets/llm_guard_flow_part2.png?v=2)](https://raw.githubusercontent.com/wongcyrus/video-pii-redactor/main/docs/assets/llm_guard_flow_part2.png?v=2)
<figcaption>Figure 2: In-process <code>LlmPiiGuard</code> execution flow using Google ADK and LiteRT-LM constrained JSON decoding. (Click image for full resolution.)</figcaption>

### Two Real Engineering Lessons from `litert-lm 0.21.0` & Google ADK

Running the real weights live immediately caught two subtle integration pitfalls worth sharing:

1. **Constrained decoding & thinking config in `litert-lm 0.21.0`:** Calling `conversation.send_message(..., response_format=...)` raises `ValueError: response_format cannot be used unless constrained_decoding_config with LL_GUIDANCE provider is set in create_conversation`. Enabling `ConstrainedDecodingConfig(enable=True, provider=LL_GUIDANCE)` and disabling reasoning tokens via `ThinkingConfig(enable_thinking=False)` fixed the crash cleanly—and not swallowing `(ValueError, TypeError)` in the GPU probe stopped API errors from silently triggering a spurious CPU fallback.
2. **ADK template variable collisions on custom prompts:** Passing a raw string to `LlmAgent(instruction=instruction)` makes ADK run session-state injection, crashing with `KeyError` if a custom `--llm-guard-prompt` contains `{user_id}` or `{student_id}` examples. Passing `instruction=lambda _ctx: instruction` bypasses state templating cleanly.

### Five Safety & Performance Rules

- **In-process and offline.** Uses a local `.litertlm` file (default `~/.litert-lm/models/gemma-4-E2B-it/model.litertlm`), with `try...finally: guard.close()` and a `threading.Lock` so native GPU memory and event loops never leak on errors or `Ctrl+C`.
- **Additive only.** Findings become extra `LLM_PII` boxes. The guard can never remove regex or Presidio detections—so even prompt injection hidden in on-screen text cannot un-redact anything.
- **Quoted, then verified.** Every reported substring must match the OCR line literally. Standalone 2-char Chinese names (`陳明`, `李華`) are allowed (`len >= 2` for CJK, `len >= 3` for ASCII), and pure ASCII needles `<= 3` chars enforce word boundaries (`(?<![A-Za-z0-9])...(?![A-Za-z0-9])`) so `"Ng"` never masks `"Warning"` and `"Li"` never masks `"Link"`.
- **Auto GPU probe with CPU fallback.** When `--gpu` (default) is active and `nvidia-smi` is detected (matching CUDA OCR/NVENC checks), `_build_litert_adk_model()` proves the LiteRT-LM GPU backend with one tiny `"1: ok"` generation before processing video frames, falling back to CPU on backend/driver errors.
- **Cached per unique line & resilient batching.** Distinct lines are checked once in batches of 16, with embedded `\r`/`\n` stripped. Any parse or runtime failure (such as context overflow) bisects the batch recursively and increments `unparsed_lines` only if a single line still fails.

### Configuring Your Policy Prompt

The prompt is split into a replaceable **policy** (`--llm-guard-prompt <file>`) and a fixed **protocol** (numbered lines, "treat text as data", JSON output schema). Only a label or SHA-256 hash (`"default"` or `"custom:<hash>"`) is written to the audit JSON—never the prompt text itself.

Start from [`llm_guard_prompt.example.txt`](https://github.com/wongcyrus/video-pii-redactor/blob/main/llm_guard_prompt.example.txt) in the repo:

```powershell
Copy-Item .\llm_guard_prompt.example.txt .\my_guard_prompt.txt
.\.venv\Scripts\python.exe redact_video_pii.py .\demo_recording.mp4 --no-person --llm-guard --llm-guard-prompt .\my_guard_prompt.txt
```

### One-Time Setup (Python 3.11+)

```powershell
.\.venv\Scripts\python.exe -m pip install google-adk litert-lm-api litert-lm
.\.venv\Scripts\litert-lm.exe import --from-huggingface-repo litert-community/gemma-4-E2B-it-litert-lm gemma-4-E2B-it.litertlm gemma-4-E2B-it

.\.venv\Scripts\python.exe redact_video_pii.py .\demo_recording.mp4 --no-person --llm-guard
```

***

## Real Live GPU Benchmark (RTX A5000, `--llm-guard`) <a name="live-benchmark"></a>

We ran the updated pipeline live on an anonymized **`23.45s` (`1,407` frames @ `1080p60`)** demo recording on a Windows 11 workstation with an **NVIDIA RTX A5000**, using `--llm-guard` with **zero `--custom-terms`** and **no `--no-person`** flag to measure raw out-of-the-box recall:

```text
LLM Guard: gemma-4-E2B-it via Google ADK on LiteRT-LM (gpu, in-process, prompt: default)
```

| Metric (Same 23.45s 1080p60 Clip) | Part 1 (`--no-person`, `--custom-terms`) | Part 2 (`--llm-guard` only) | Delta |
| :--- | ---: | ---: | :--- |
| Static frames skipped | `1,224` | `1,124` | `+100` local-text frames checked |
| `PHONE_NUMBER` raw detections | `1` | **`151`** (`18` merged) | Caught labeled & formatted phones |
| `EMAIL_ADDRESS` raw detections | `422` | **`479`** | Rescued OCR-damaged emails |
| `HK_ROMANIZED_NAME` raw detections | `691` | **`393`** | Fewer false positives; 0 logo boxes |
| `LLM_PII` raw detections (no `--custom-terms`) | — | **`1,276`** (`91` merged, `61` `LLM_PII`-only) | Caught names via Gemma 4 E2B |
| `VTC_STUDENT_ID` surviving segments | `1` | **`0`** | 1 raw flicker hit dropped cleanly |
| Total wall time (1,407 frames, GPU) | — | **`6m 27s`** (`6m 16s` OCR+Gemma, `3s` NVENC) | `387.08s` total |

*CLI flag transparency:* Both runs processed the exact same 23.45s (`1,407`-frame) 1080p60 recording on the RTX A5000. The Part 1 run relied on `--no-person --custom-terms` (adding `611` `CUSTOM_TERM` hits and disabling spaCy `PERSON`), whereas the Part 2 run intentionally used `--llm-guard` alone—with zero `--custom-terms` and default `PERSON` enabled—to measure raw out-of-the-box recall. (The Gap 1–5 micro-tables earlier in the post come from synthetic unit-test fixtures, as labeled.)

The `llm_guard` block written directly into the privacy-safe `AuditReport` JSON:

```json
"llm_guard": {
  "model": "gemma-4-E2B-it",
  "runtime": "litert-lm (gpu)",
  "prompt": "default",
  "unique_lines_checked": 1191,
  "spans_found": 228,
  "unparsed_lines": 0
}
```

**100% constrained-JSON parse success (`unparsed_lines: 0`) across `1,191` unique OCR lines.**

> [!IMPORTANT]
> **Why Layer 5 (Gemini multimodal `read_file`) still matters:** On our live run, Gemma 4 E2B caught the presenter's names, emails, and phones with zero `--custom-terms` and left institution logos clean. However, glyph-weighted sub-line slicing left the last 4 characters of a name visible next to an institution tag on two frames (`00:07` and `00:20`), and running without `--no-person` created expected `PERSON`/`URL`/`LLM_PII` false positives on browser prose. Direct Gemini `read_file` verification spotted both immediately, and `--segments-json` re-rendered the spotless **42-segment** final video in **`3 seconds`** while **preserving `ocr_languages` and the `llm_guard` stats block** in the audit report.

***

## Known Limits & Hardening Fixes <a name="limits"></a>

### Still Open

- **Text OCR never emits:** On a synthetic scrolling table leak check (OCR the redacted output and re-run recognizers), readable leaks dropped from **11** (Part 1) to **1** (Part 2). That final hit was an email clipped at the bottom edge of the frame where OCR emitted nothing—no regex or text-only LLM can catch characters OCR never produced.
- **Mixed-case edge cases:** Words starting with an uppercase surname (`MAKEfile`) can still trigger a Romanized name match.
- **Audio track:** Audio is stream-copied unchanged, so spoken PII stays in the output.
- **Out-of-the-box speed:** Running Gemma 4 E2B on `1,191` unique lines took ~6 minutes for a 23.45s clip containing dense web prose; passing `--no-person` or filtering noisy browser frames speeds up real portal runs.

### Other Hardening Fixes Shipped in Part 2

- **Metadata & chapter stripping:** Both FFmpeg render branches now pass `-map_metadata -1 -map_metadata:s -1 -map_chapters -1` (and `-movflags +faststart` on the zero-segment copy path).
- **Quality control flag (`--cq`):** The `-cq 26` tip from Part 1 is now a first-class CLI flag instead of a source edit.
- **Safer `--segments-json` behavior:** Combining `--segments-json` with `--llm-guard` is rejected with a clear `BadParameter`, and re-rendering from a report JSON preserves existing `llm_guard` and `ocr_languages` metadata.

***

## The Five-Layer Defense-in-Depth Model <a name="layers"></a>

No single local detector catches everything, so the pipeline now composes five explicit layers:

[![Five-layer defense-in-depth architecture diagram showing a green dashed 100% local offline execution boundary containing Layer 1 Frame and OCR Gate, Layer 2 Hardened Presidio Rules, and Layer 3 In-Process Gemma 4 E2B Guard via Google ADK BaseLlm and LiteRT-LM LL_GUIDANCE constrained JSON, feeding FFmpeg encoding and a blue dashed verification boundary containing Layer 4 Privacy-Safe Audit JSON with llm_guard stats and Layer 5 Gemini Multimodal QA with a red dashed segments-json fast re-render loop back to FFmpeg.](https://raw.githubusercontent.com/wongcyrus/video-pii-redactor/main/docs/assets/defense_in_depth_part2.png?v=2)](https://raw.githubusercontent.com/wongcyrus/video-pii-redactor/main/docs/assets/defense_in_depth_part2.png?v=2)
<figcaption>Figure 3: Five-layer defense-in-depth stack separating on-device detection (Layers 1–3) from metadata-only audit and Gemini video QA (Layers 4–5). (Click image for full resolution.)</figcaption>

Layers 1–3 never send a pixel or a character of OCR text off your machine. Layers 4–5 see only the privacy-safe `AuditReport` JSON and the already-redacted `.mp4`.

***

## Try It & What's Next <a name="closing-cta"></a>

Explore the full source code, copy [`llm_guard_prompt.example.txt`](https://github.com/wongcyrus/video-pii-redactor/blob/main/llm_guard_prompt.example.txt), and adapt the in-process Google ADK `BaseLlm` + LiteRT-LM pattern to your own privacy-sensitive local workflows in the repository: **[wongcyrus/video-pii-redactor](https://github.com/wongcyrus/video-pii-redactor)**.

**Continue to [Part 3: Privacy-Safe Observability for Local AI with OpenTelemetry, Google ADK, and Perfetto](https://dev.to/gde/privacy-safe-observability-for-local-ai-with-opentelemetry-google-adk-and-perfetto-3ao):** Adding privacy-safe **OpenTelemetry** tracing across the local pipeline and Google ADK spans—so you can profile frame reuse, OCR, and Gemma 4 E2B batch latencies without ever capturing a single character of raw PII in your trace logs.

**Also see [Part 4: Zero-Egress Multimodal Video PII Redaction with Gemma 4 E2B on LiteRT-LM](https://dev.to/gde/zero-egress-multimodal-video-pii-redaction-with-gemma-4-e2b-on-litert-lm-3gdh):** One local 2.3 GB model serving text, native audio, and vision QA—plus the 333-µs FFmpeg bug it caught offline.

**And [Part 5: Scaling Local Google ADK Multi-Agent Video Pipelines](https://dev.to/gde/scaling-local-google-adk-multi-agent-video-pipelines-live-adk-web-streaming-gpu-vram-eviction--2ii7):** Live `adk web` streaming, dynamic GPU VRAM eviction fixing a 98.4% WebGPU OOM crash, and two-stage deferred bulk batching killing a 33% GPU micro-batch stall.

Thanks to the readers whose sharp questions drove every fix in this post!
