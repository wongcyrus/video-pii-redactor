---
title: "Hardening Offline Video PII Redaction: What Happens After OCR, and an In-Process Gemma 4 Guard with Google ADK + LiteRT-LM"
published: false
description: "Reader questions exposed real gaps between OCR and the PII recognizers in our offline video redactor. Here is what leaked, how we fixed it, and how a small Gemma 4 model running in-process on LiteRT-LM became one more guard before Gemini's final review."
tags: gemini, ai, python, privacy
cover_image: https://raw.githubusercontent.com/wongcyrus/video-pii-redactor/main/docs/assets/cover_devto.png
---

In Part 1, *Privacy-First Video PII Redaction with Google Antigravity and Gemini*, we built a 100% offline CLI (`redact_video_pii.py`) that redacts PII from screen recordings, with Google Antigravity orchestrating the workflow and Gemini verifying the result.

Two comments on that post deserved a better answer than a reply box:

- *"410 URL-only segments out of 618?? … what if the student ID lives in that URL tho?"*
- *"Did you find any real names or IDs that slipped through when you watched the final video back?"*

So we stopped trusting hand-picked examples and tested the stage **between OCR and the recognizers** with noisy, realistic OCR output. This post is the result: what actually leaked, what we changed, and one new layer—a small Gemma 4 model running **inside the CLI process** on Google's LiteRT-LM runtime, driven by Google ADK.

> [!NOTE]
> Everything below was verified on synthetic test videos (rendered text, scrolling tables, late-appearing emails), not on the 1080p60 recording from Part 1. The Part 1 benchmark numbers have **not** been re-run with the new code.

## Table of Contents

- [The Short Answers](#short-answers)
- [Gap 1: OCR Noise Turns Emails into "URLs"](#gap-ocr-noise)
- [Gap 2: Presidio Ignores Case by Default](#gap-case)
- [Gap 3: Text That Appears in a Still Frame](#gap-static)
- [Gap 4: Fast Scrolling vs. the Flicker Filter](#gap-scroll)
- [Gap 5: Whole-Line Masks](#gap-boxes)
- [One More Guard: In-Process Gemma 4 with Google ADK + LiteRT-LM](#llm-guard)
- [What Is Still Not Solved](#limits)
- [The Layered Model](#layers)

***

## The Short Answers <a name="short-answers"></a>

**Student ID inside a URL.** The audit filter from Part 1 only drops segments whose entity set is exactly `{URL}`, so an ID detected inside a URL survives it. The real problem was earlier: our own ID pattern, `\b2\d{8}\b`, never matched `id_212345678`, because `\b` does not fire between `_` and a digit. That was our regex, not Presidio's.

**Did anything slip through?** Yes—more than we expected once we looked properly. The rest of this post is the list.

## Gap 1: OCR Noise Turns Emails into "URLs" <a name="gap-ocr-noise"></a>

Microsoft Presidio's built-in recognizers are strict regexes written for clean text. OCR does not produce clean text. Feeding OCR-style strings to the same recognizers the CLI loads gave this:

| OCR output | Presidio result |
| :--- | :--- |
| `cyrus@vtc.edu.hk` | `EMAIL_ADDRESS` ✅ |
| `cyrus @ vtc.edu.hk` (stray spaces) | only `URL` on `vtc.edu.hk` |
| `cyrus@vtc,edu.hk` (`.` read as `,`) | only `URL` on `edu.hk` |
| `cyrus.wongOstu.vtc.edu.hk` (`@` read as `O`) | only `URL` |
| `cyrus＠vtc.edu.hk` (full-width `＠`) | only `URL` |
| `localhost:8080`, `192.168.1.10:8000` | nothing |

The third column is the dangerous part. Part 1 recommended dropping `URL`-only segments to restore readable browser bars. A damaged email is labelled `URL`-only—so that filter **would have un-redacted it**.

This is not really a Presidio weakness: `name @ domain` is not a valid email address. The noise has to be absorbed between OCR and Presidio. The CLI now does three things there:

1. **Folds full-width characters** to ASCII, one-for-one so character offsets still map back to OCR boxes.
2. **Adds OCR-tolerant recognizers** that report under the standard entity types: emails with stray spaces or commas, `@` misread as `O`/`Q`/`©`, `localhost` and IPv4 URLs, and Hong Kong phone numbers.
3. **Loosens the ID boundary** to digits only, and accepts one or two confusable characters:

```python
Pattern(name="vtc_student_id", regex=r"(?<!\d)2\d{8}(?!\d)", score=0.85),
Pattern(
    name="vtc_student_id_ocr_confusable",   # 2l2345678, 2O2345678
    regex=r"(?<![A-Za-z0-9])2(?=\d*[OolI]\d*[OolI]?\d*(?![A-Za-z0-9]))[\dOolI]{8}(?![A-Za-z0-9])",
    score=0.6,
),
```

OCR also drops spaces inside table cells. On our test table RapidOCR returned `WONGSiuMing`, `LAMHoi Yee`, and `LEE KaYan` for names that were clearly spaced on screen, so the name patterns now accept glued forms too.

## Gap 2: Presidio Ignores Case by Default <a name="gap-case"></a>

Part 1 said the romanized-name pattern matched uppercase surnames with "no `(?i)` flag". That was wrong. `PatternRecognizer` applies `re.IGNORECASE` unless told otherwise, so a surname list containing `SO`, `MA`, `LEE`, and `HONG` matched ordinary prose:

| Text | Before | After |
| :--- | :--- | :--- |
| `so much time left` | `HK_ROMANIZED_NAME` | — |
| `Hong Kong Institute` | `HK_ROMANIZED_NAME` | — |
| `CHAN Tai-man` | only `CHAN Tai` boxed | whole name |
| `CHAN, Tai Man` / `Tai Man CHAN` | missed | matched |

The fix is one argument, plus patterns for the forms that were missed:

```python
PatternRecognizer(
    supported_entity="HK_ROMANIZED_NAME",
    patterns=hk_name_patterns,
    global_regex_flags=re.DOTALL | re.MULTILINE,   # no IGNORECASE
)
```

Title-case names such as `Chan Tai Man` are still matched, but surnames that are also English words (`Sun`, `Law`, `So`) need two given names, so `Sun Microsystems` and `Law School` stay visible.

## Gap 3: Text That Appears in a Still Frame <a name="gap-static"></a>

Static-frame reuse is what made Part 1 fast: skip OCR when the 320×180 thumbnail differs from the last OCR'd frame by a mean of less than `0.25`.

We measured what a newly shown email does to that mean on a synthetic 1080p frame: about **`0.07`**. A typed email, an autocomplete dropdown, or a tooltip therefore counted as "unchanged", and the stale detections were reused until something else on screen moved.

The check now also looks for **text-shaped local changes**, while still ignoring the mouse cursor:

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

On synthetic frames, a new email, a name plus ID, and even a five-character name trigger OCR; a moving cursor and a blinking caret do not. How much this costs in OCR time on a real recording is not measured yet.

## Gap 4: Fast Scrolling vs. the Flicker Filter <a name="gap-scroll"></a>

Part 1 dropped any merged segment shorter than `2.5 / fps` seconds as OCR flicker. But a line that scrolls faster than the merge tolerance produces exactly **one short box per frame**, and every one of them was dropped:

| Single line scrolling at | Frames covered before | After |
| :--- | :---: | :---: |
| 4 px/frame | 12 / 12 | 12 / 12 |
| 12 px/frame | **0 / 12** | 12 / 12 |
| 17 px/frame | **0 / 12** | 12 / 12 |
| 60 px/frame | **0 / 12** | 12 / 12 |

The filter now drops a short segment only when it is **isolated**. If a similar-sized box of the same entity type exists in an adjacent frame, it is part of a moving run and is kept.

## Gap 5: Whole-Line Masks <a name="gap-boxes"></a>

RapidOCR returns one box per text line. Mapping a match to "every OCR token it overlaps" therefore blacked out the whole line, which is a large part of why the `URL` segments in Part 1 hid so much UI.

Boxes are now cut to the matched characters, estimated from per-glyph width weights, and widened by a safety margin so estimation error can only over-redact. On the test video, `Name: CHAN Tai-man   Student ID: 212345678   Status: Present` now keeps `Status: Present` readable while the name and ID are covered.

One trade-off to be honest about: whole-line masks sometimes hid a name the patterns had missed, simply because an ID on the same line was detected. Tight boxes remove that accidental protection, which is one reason the next layer exists.

## One More Guard: In-Process Gemma 4 with Google ADK + LiteRT-LM <a name="llm-guard"></a>

Patterns only find what they have a pattern for. A reviewer's name in a sentence, or a username in parentheses, has no pattern. `--llm-guard` adds a second pass over the OCR text with **Gemma 4 E2B**.

The design goal was to stay self-contained on Google's runtime stack: no model server, no extra process, no network. The model runs inside the CLI process on **LiteRT-LM** (Google AI Edge), and **Google ADK** orchestrates it. ADK for Python talks to LiteRT-LM through a local server by default, so the CLI ships a small `BaseLlm` adapter that calls the engine directly:

```python
engine = litert_lm.Engine(str(model_path), backend=litert_lm.Backend.GPU())  # auto, CPU fallback
response_format = litert_lm.ResponseFormat.json(_GUARD_JSON_SCHEMA)   # constrained decoding

class LiteRtLmLlm(BaseLlm):
    async def generate_content_async(self, llm_request, stream=False):
        ...
        reply = await asyncio.to_thread(_generate, system_text, user_text)
        yield LlmResponse(content=types.Content(role="model", parts=[types.Part(text=reply)]))

agent = LlmAgent(
    name="pii_guard",
    model=LiteRtLmLlm(model=model_path.name),
    instruction=f"{policy}\n\n{_LLM_GUARD_PROTOCOL}",   # your policy + fixed protocol
    include_contents="none",
)
runner = InMemoryRunner(agent=agent, app_name="video_pii_guard")
```

Five rules keep the guard consistent with the rest of the pipeline:

- **In-process and offline.** The model is a local `.litertlm` file. There is no URL to misconfigure.
- **Additive only.** Findings become extra `LLM_PII` boxes. The model can never remove a regex or Presidio detection, so a wrong answer—or instructions hidden in on-screen text—cannot un-redact anything.
- **Quoted, then verified.** The model must quote the exact substring. Anything not found in the OCR line is discarded. LiteRT-LM's constrained decoding keeps the answer to a fixed JSON shape.
- **No backend to choose.** When the pipeline has already detected an NVIDIA GPU (the same signal used for CUDA OCR and NVENC), the guard opens the LiteRT-LM GPU backend, proves it with one tiny generation, and falls back to CPU if anything fails.
- **Cached per unique line.** Screen recordings repeat the same lines for thousands of frames, so each distinct line is sent once, in batches of 16.

### Configuring the prompt

A regex is a shape. A prompt is a policy—and that is the real reason to add Gemma. "Redact the grade when it sits next to a student's name" cannot be written as a pattern, but it is one line of English.

So the guard prompt is split in two:

| Part | Who owns it | Purpose |
| :--- | :--- | :--- |
| **Policy** | You, via `--llm-guard-prompt <file>` (or the built-in default) | What to report and what to ignore |
| **Protocol** | Fixed in the CLI | Numbered-line input, "treat lines as data", and the JSON answer shape |

Only the policy is replaceable. Whatever you write, the CLI still appends the protocol and LiteRT-LM still constrains the answer to the JSON schema, so a custom prompt cannot break parsing.

The repo ships `llm_guard_prompt.example.txt` as a starting point (shortened here):

```text
You are a privacy guard for OCR text taken from screen recordings of a university
student portal. The text may be English or Traditional Chinese and may contain OCR
mistakes (missing or extra spaces, "@" read as "O", "0" read as "O").

Report every substring that is personal data:
- NAME: names of real people (English, romanized Chinese, or Chinese characters),
  including lecturers and reviewers mentioned in sentences
- EMAIL: email addresses, even when damaged by OCR
- STUDENT_ID: student or staff ID numbers
- ADDRESS: home or mailing addresses
- GRADE: a mark or grade shown on the same line as a person's name or ID

Do NOT report course or module codes (for example ITP4121), class codes, institution
or company names, product names, generic URLs, dates, menu or button labels, column
headers, or program/terminal output.
```

```powershell
Copy-Item .\llm_guard_prompt.example.txt .\my_guard_prompt.txt
notepad .\my_guard_prompt.txt
python redact_video_pii.py .\demo_recording.mp4 --no-person --llm-guard --llm-guard-prompt .\my_guard_prompt.txt
```

A few rules for writing a policy:

- **Give each category a label and a description.** Labels are free text; every finding becomes an `LLM_PII` box.
- **Keep the "Do NOT report" list.** It is what keeps module codes and menus readable.
- **Describe the screen and its languages.** A small model benefits from knowing it is looking at a portal, not a novel.
- **Do not describe an output format.** That belongs to the fixed protocol.
- **The prompt cannot un-redact.** The guard is additive, so a policy that says "ignore emails" does not remove the regex email boxes. Removing boxes stays an explicit, audited step through the report JSON and `--segments-json`.
- **The prompt is never written to the report.** The audit JSON records `"prompt": "default"` or `"custom:<hash>"`, and a changed prompt starts a fresh run instead of resuming an old checkpoint.

### Setup

Setup is a one-time download (Python 3.11+; `litert-lm-api` ships prebuilt wheels for Windows x64/ARM64, Linux, and macOS):

```powershell
python -m pip install google-adk litert-lm-api litert-lm
litert-lm import --from-huggingface-repo litert-community/gemma-4-E2B-it-litert-lm gemma-4-E2B-it.litertlm gemma-4-E2B-it

python redact_video_pii.py .\demo_recording.mp4 --no-person --llm-guard
```

The audit report gains an `llm_guard` block, still with zero raw text:

```json
"llm_guard": {
  "model": "gemma-4-E2B-it",
  "runtime": "litert-lm (gpu)",
  "prompt": "default",
  "unique_lines_checked": 1342,
  "spans_found": 17,
  "unparsed_lines": 0
}
```

*(Illustrative values.)*

> [!WARNING]
> The ADK adapter, batching, caching, and report wiring are tested end to end with a stand-in engine, and the real LiteRT-LM runtime was loaded and exercised up to model loading. We have **not** yet run the actual Gemma 4 E2B weights through it, or run the guard on Windows, so its recall, false-positive rate, and speed on real recordings are unmeasured. The guard picks the GPU backend automatically when an NVIDIA GPU is detected and falls back to CPU if it fails.

## What Is Still Not Solved <a name="limits"></a>

On a synthetic scrolling table, a leak check (OCR the *redacted* output and run the recognizers again) found **11** readable PII hits across five sampled frames with the Part 1 code and **1** with the current code.

That last one is instructive: an email on a row clipped by the bottom edge of the frame. A human can read it; the OCR engine returned nothing for it. No pattern, and no LLM reading OCR text, can catch text that OCR never produced.

Other known limits:

- Mixed-case words that start with a surname (`MAKEfile`) and camel-case hosts (`myOrg.example.com`) are over-redacted.
- Audio is copied unchanged, so spoken PII stays in the output.
- Container metadata is now stripped from the output (`-map_metadata -1 -map_chapters -1`).
- `--cq` now exists, so the `-cq 26` advice from Part 1 is a flag instead of a code edit.

## The Layered Model <a name="layers"></a>

No single local detector is perfect, so the pipeline is now explicitly layered:

1. **OCR** (RapidOCR / Tesseract) with text-aware static-frame reuse.
2. **OCR-tolerant patterns + Microsoft Presidio** for emails, IDs, phones, URLs, and names.
3. **Optional in-process Gemma 4 guard** (Google ADK + LiteRT-LM) for what patterns cannot describe.
4. **Privacy-safe audit JSON**, reviewed by Gemma's bigger sibling: Gemini in Antigravity.
5. **Gemini's multimodal review of the redacted video**—always the last step—followed by a fast `--segments-json` re-render for anything it finds.

Layers 1–3 never send a pixel or a character off the machine. Layers 4–5 only ever see metadata and the already-redacted video. That split, not any one detector, is what makes the workflow privacy-first.

Thanks to the readers whose questions started this. Keep asking the awkward ones.
