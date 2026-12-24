from __future__ import annotations

import asyncio
import inspect
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, AsyncGenerator, Callable, Optional

from google.adk.agents import BaseAgent, LoopAgent, ParallelAgent, SequentialAgent
from google.adk.agents.invocation_context import InvocationContext
from google.adk.events import Event, EventActions
from google.adk.runners import InMemoryRunner
from google.adk.tools import FunctionTool
from google.genai import types as genai_types
from pydantic import PrivateAttr

_USAGE_GUIDE = (
    "Provide a local .mp4 path (quoted if it contains spaces) plus optional CLI flags.\n"
    "Examples:\n"
    '  "path/to/recording.mp4" --ocr-model mobile --sample-fps 2.0\n'
    '  "path/to/recording.mp4" --ocr-model server --no-sample --static-mode tile --llm-guard --redact-audio --self-heal\n'
    "Supported flags: --ocr-model, --ocr-engine, --workers, --gpu/--no-gpu, --sample/--no-sample, --sample-fps, "
    "--static-mode, --llm-guard, --redact-audio, --audio-redact-mode, --no-parallel-audio, "
    "--vlm-verify, --vlm-verify-mode, --vlm-verify-fps, --self-heal, --self-heal-max-iters, "
    "--redact-faces, --no-redact-qr, --mute-audio, --no-person, --cq, --trace"
)

# Runtime-only async gating events (never placed inside JSON session.state)
_VIDEO_DONE_EVENTS: dict[str, asyncio.Event] = {}


def refine_flagged_frames_tool(
    frames_flagged: int,
    new_boxes_found: int,
    rerendered: bool,
) -> dict[str, Any]:
    """Summarize a targeted 2.0x high-sensitivity OCR self-healing refinement pass."""
    return {
        "frames_flagged": frames_flagged,
        "new_boxes_found": new_boxes_found,
        "rerendered": rerendered,
    }


_refine_summary_tool = FunctionTool(refine_flagged_frames_tool)


def _extract_user_text(ctx: InvocationContext) -> str:
    uc = getattr(ctx, "user_content", None)
    if uc is None or not getattr(uc, "parts", None):
        return ""
    return " ".join(getattr(p, "text", "") or "" for p in uc.parts).strip()


def _parse_adk_chat_command(raw_text: str) -> Optional[dict[str, Any]]:
    """
    Parse a user chat message containing a local .mp4 path (preserving Windows
    backslashes and spaces) plus optional video-pii-redactor flags.
    """
    text = raw_text.strip()
    if not text:
        return None

    match = re.search(r'["\']([^"\']+\.mp4)["\']', text, flags=re.IGNORECASE)
    if match:
        video_str = match.group(1).strip()
        flags_text = text[: match.start()] + " " + text[match.end() :]
    else:
        match = re.search(
            r'([A-Za-z]:\\[^"\r\n]*?\.mp4|/[^"\r\n]*?\.mp4|[^\s"\']+\.mp4)',
            text,
            flags=re.IGNORECASE,
        )
        if not match:
            return None
        video_str = match.group(1).strip()
        flags_text = text[: match.start()] + " " + text[match.end() :]

    video_path = Path(video_str).expanduser()
    if not video_path.is_file():
        return None

    tokens = flags_text.split()
    cfg: dict[str, Any] = {
        "input_video": str(video_path),
        "ocr_model": "auto",
        "ocr_engine": "rapidocr",
        "workers": 0,
        "use_gpu": True,
        "no_sample": True,
        "sample_fps": 2.0,
        "static_mode": "tile",
        "llm_guard": False,
        "redact_audio": False,
        "audio_redact_mode": "mute",
        "parallel_audio": True,
        "vlm_verify": False,
        "vlm_verify_mode": "keyframes",
        "vlm_verify_fps": 1.0,
        "self_heal": False,
        "self_heal_max_iters": 2,
        "redact_faces": False,
        "redact_qr": True,
        "mute_audio": False,
        "no_person": False,
        "cq": 20,
        "trace": False,
        "padding": 6,
        "min_score": 0.4,
        "scene_threshold": 12.0,
        "static_refresh_frames": 120,
        "box_color": "#111111",
    }

    i = 0
    while i < len(tokens):
        tok = tokens[i].lower()
        nxt = tokens[i + 1] if i + 1 < len(tokens) else None
        if tok == "--ocr-model" and nxt:
            cfg["ocr_model"] = nxt.lower()
            i += 2
        elif tok == "--ocr-engine" and nxt:
            cfg["ocr_engine"] = nxt.lower()
            i += 2
        elif tok == "--workers" and nxt:
            cfg["workers"] = max(0, min(16, int(nxt)))
            i += 2
        elif tok == "--gpu":
            cfg["use_gpu"] = True
            i += 1
        elif tok == "--no-gpu":
            cfg["use_gpu"] = False
            i += 1
        elif tok == "--sample":
            cfg["no_sample"] = False
            i += 1
        elif tok == "--no-sample":
            cfg["no_sample"] = True
            i += 1
        elif tok == "--sample-fps" and nxt:
            cfg["sample_fps"] = max(0.1, min(30.0, float(nxt)))
            i += 2
        elif tok == "--static-mode" and nxt:
            cfg["static_mode"] = nxt.lower()
            i += 2
        elif tok == "--llm-guard":
            cfg["llm_guard"] = True
            i += 1
        elif tok == "--no-llm-guard":
            cfg["llm_guard"] = False
            i += 1
        elif tok == "--redact-audio":
            cfg["redact_audio"] = True
            i += 1
        elif tok == "--no-redact-audio":
            cfg["redact_audio"] = False
            i += 1
        elif tok == "--audio-redact-mode" and nxt:
            cfg["audio_redact_mode"] = nxt.lower()
            i += 2
        elif tok == "--parallel-audio":
            cfg["parallel_audio"] = True
            i += 1
        elif tok == "--no-parallel-audio":
            cfg["parallel_audio"] = False
            i += 1
        elif tok == "--vlm-verify":
            cfg["vlm_verify"] = True
            i += 1
        elif tok == "--vlm-verify-mode" and nxt:
            cfg["vlm_verify_mode"] = nxt.lower()
            i += 2
        elif tok == "--vlm-verify-fps" and nxt:
            cfg["vlm_verify_fps"] = max(0.1, min(30.0, float(nxt)))
            i += 2
        elif tok == "--self-heal":
            cfg["self_heal"] = True
            i += 1
        elif tok == "--no-self-heal":
            cfg["self_heal"] = False
            i += 1
        elif tok == "--self-heal-max-iters" and nxt:
            cfg["self_heal_max_iters"] = max(1, min(5, int(nxt)))
            i += 2
        elif tok == "--redact-faces":
            cfg["redact_faces"] = True
            i += 1
        elif tok == "--no-redact-faces":
            cfg["redact_faces"] = False
            i += 1
        elif tok == "--redact-qr":
            cfg["redact_qr"] = True
            i += 1
        elif tok == "--no-redact-qr":
            cfg["redact_qr"] = False
            i += 1
        elif tok == "--mute-audio":
            cfg["mute_audio"] = True
            i += 1
        elif tok == "--no-person":
            cfg["no_person"] = True
            i += 1
        elif tok == "--cq" and nxt:
            cfg["cq"] = max(0, min(51, int(nxt)))
            i += 2
        elif tok == "--trace":
            cfg["trace"] = True
            i += 1
        else:
            i += 1
    return cfg


def _invoke_hook_with_progress(
    hook: Callable[..., Any],
    args: tuple[Any, ...],
    on_progress: Callable[[dict[str, Any]], None],
) -> Any:
    """Pass `on_progress` only when the hook accepts it (keeps existing hooks compatible)."""
    try:
        sig = inspect.signature(hook)
        if "on_progress" in sig.parameters or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        ):
            return hook(*args, on_progress=on_progress)
    except (TypeError, ValueError):
        pass
    return hook(*args)


async def _run_with_live_events(
    worker_fn: Callable[[Callable[[dict[str, Any]], None]], Any],
    author: str,
    format_progress: Callable[[dict[str, Any]], tuple[str, dict[str, Any]]],
    result_holder: dict[str, Any],
) -> AsyncGenerator[Event, None]:
    """
    Run a blocking stage on a worker thread and stream every `on_progress(payload)`
    immediately as a live Google ADK Event (zero buffering until completion).
    """
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()

    def _on_progress(payload: dict[str, Any]) -> None:
        loop.call_soon_threadsafe(queue.put_nowait, ("progress", payload))

    def _thread_main() -> None:
        try:
            result_holder["value"] = worker_fn(_on_progress)
            loop.call_soon_threadsafe(queue.put_nowait, ("done", None))
        except Exception as exc:
            loop.call_soon_threadsafe(queue.put_nowait, ("error", exc))

    worker_task = asyncio.create_task(asyncio.to_thread(_thread_main))
    try:
        while True:
            kind, payload = await queue.get()
            if kind == "progress":
                text, delta = format_progress(payload)
                yield Event(
                    author=author,
                    actions=EventActions(state_delta=delta) if delta else EventActions(),
                    content=genai_types.Content(
                        role="model", parts=[genai_types.Part(text=text)]
                    ),
                )
            elif kind == "error":
                raise payload
            elif kind == "done":
                break
    finally:
        await worker_task


class IntakeConfigAgent(BaseAgent):
    """Parses the adk web chat prompt into validated local redaction config & video header."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(name="intake_config_agent", **kwargs)

    async def _run_async_impl(self, ctx: InvocationContext) -> AsyncGenerator[Event, None]:
        raw_text = _extract_user_text(ctx)
        cfg = _parse_adk_chat_command(raw_text)
        if cfg is None:
            delta = {"pipeline_abort": True}
            ctx.session.state.update(delta)
            yield Event(
                author=self.name,
                actions=EventActions(state_delta=delta),
                content=genai_types.Content(
                    role="model",
                    parts=[genai_types.Part(text=_USAGE_GUIDE)],
                ),
            )
            return

        import shutil
        import redact_video_pii as rvp

        video_path = Path(cfg["input_video"])
        total_frames, fps, duration_sec, width, height = await asyncio.to_thread(
            rvp._read_video_header, video_path
        )
        use_gpu = bool(cfg.get("use_gpu", True)) and shutil.which("nvidia-smi") is not None
        cached_workers = (
            await asyncio.to_thread(
                rvp._lookup_optimal_ocr_workers,
                rvp.OcrEngine(cfg["ocr_engine"]),
                rvp.OcrModel(cfg["ocr_model"]),
                use_gpu,
                width,
                height,
                rvp.LLM_GUARD_DEFAULT_MODEL,
                False,
            )
            if int(cfg.get("workers", 0)) == 0
            else None
        )
        cached_parallel_ok = await asyncio.to_thread(
            rvp._lookup_parallel_supported,
            use_gpu,
            width,
            height,
            rvp.LLM_GUARD_DEFAULT_MODEL,
        )
        effective_parallel_audio = bool(cfg.get("parallel_audio", True)) and (
            cached_parallel_ok is not False
        )
        cfg["effective_parallel_audio"] = effective_parallel_audio
        resolved_workers = int(cfg.get("workers", 0)) or cached_workers or 0
        workers_note = (
            f"{cfg['workers']} (explicit)"
            if int(cfg.get("workers", 0)) > 0
            else (
                f"{cached_workers} (cached benchmark)"
                if cached_workers
                else "auto"
            )
        )
        _VIDEO_DONE_EVENTS[ctx.session.id] = asyncio.Event()

        header = {
            "filename": video_path.name,
            "width": width,
            "height": height,
            "fps": round(fps, 2),
            "total_frames": total_frames,
            "duration_sec": round(duration_sec, 2),
        }
        delta = {
            "pipeline_abort": False,
            "config": cfg,
            "video_header": header,
            "resolved_workers": resolved_workers,
        }
        ctx.session.state.update(delta)
        summary = (
            f"Loaded {video_path.name} ({width}x{height}, {duration_sec:.2f}s, "
            f"{total_frames:,} frames @ {fps:.2f} fps) | "
            f"ocr={cfg['ocr_model']} | gpu={'ON' if use_gpu else 'OFF'} | "
            f"workers={workers_note} | "
            f"parallel_audio={'ON' if effective_parallel_audio else 'OFF (sequential)'} | "
            f"static_mode={cfg['static_mode']} | llm_guard={cfg['llm_guard']} | "
            f"redact_audio={cfg['redact_audio']} | vlm_verify={cfg['vlm_verify']} | "
            f"self_heal={cfg['self_heal']}"
        )
        yield Event(
            author=self.name,
            actions=EventActions(state_delta=delta),
            content=genai_types.Content(
                role="model", parts=[genai_types.Part(text=summary)]
            ),
        )


class VideoOcrGuardAgent(BaseAgent):
    """Runs frame streaming, OCR, Presidio analysis, and optional Gemma 4 Text Guard."""

    _hook: Optional[Callable[..., dict[str, Any]]] = PrivateAttr(default=None)

    def __init__(self, hook: Optional[Callable[..., dict[str, Any]]] = None, **kwargs: Any) -> None:
        super().__init__(name="video_ocr_guard_agent", **kwargs)
        self._hook = hook

    async def _run_async_impl(self, ctx: InvocationContext) -> AsyncGenerator[Event, None]:
        def _signal_video_done() -> None:
            ev = _VIDEO_DONE_EVENTS.get(ctx.session.id)
            if ev is not None:
                ev.set()

        if ctx.session.state.get("pipeline_abort"):
            _signal_video_done()
            return

        holder: dict[str, Any] = {}

        def _fmt(p: dict[str, Any]) -> tuple[str, dict[str, Any]]:
            if p.get("event") in ("vram_scale", "llm_guard"):
                default_msg = (
                    "Dynamic VRAM scaling"
                    if p.get("event") == "vram_scale"
                    else "Gemma 4 Text Guard update"
                )
                return (
                    str(p.get("message", default_msg)),
                    {"ocr_progress": dict(p)},
                )
            w_tag = f" [{p['active_workers']}w]" if p.get("active_workers") else ""
            text = (
                f"Video OCR{w_tag}: {p.get('frames_done', 0)}/{p.get('total_frames', 0)} frames | "
                f"{p.get('roi_frames', 0)} dirty-ROI | {p.get('static_reused', 0)} static skipped | "
                f"{p.get('detections', 0)} detections"
            )
            return text, {"ocr_progress": dict(p)}

        try:
            if self._hook is not None:
                async for ev in _run_with_live_events(
                    lambda on_prog: _invoke_hook_with_progress(self._hook, (), on_prog),
                    self.name,
                    _fmt,
                    holder,
                ):
                    yield ev
                state_delta = dict(holder.get("value") or {})
                ctx.session.state.update(state_delta)
                yield Event(
                    author=self.name,
                    actions=EventActions(state_delta=state_delta),
                    content=genai_types.Content(
                        role="model",
                        parts=[genai_types.Part(text="Video OCR + Presidio + Guard scan completed.")],
                    ),
                )
                return

            cfg = ctx.session.state.get("config")
            if not cfg:
                return

            def _real_ocr(on_progress: Callable[[dict[str, Any]], None]) -> dict[str, Any]:
                import shutil
                import redact_video_pii as rvp

                video_path = Path(cfg["input_video"])
                ocr_engine = rvp.OcrEngine(cfg["ocr_engine"])
                ocr_model = rvp.OcrModel(cfg["ocr_model"])
                static_mode = rvp.StaticMode(cfg["static_mode"])
                use_gpu = bool(cfg.get("use_gpu", True)) and shutil.which("nvidia-smi") is not None
                if ocr_engine == rvp.OcrEngine.TESSERACT:
                    ocr_lang = rvp.configure_tesseract()
                    rapidocr_cuda = False
                    ocr_scale = 2.0
                else:
                    ocr_lang = "ch+en"
                    rapidocr_cuda = rvp.probe_rapidocr_cuda(ocr_model=ocr_model) if use_gpu else False
                    ocr_scale = 1.0

                analyzer, target_entities = rvp.build_analyzer(
                    custom_terms=[], include_person=not cfg["no_person"]
                )
                guard_holder: list[Any] = []
                guard_factory: Optional[Callable[[], Any]] = None
                llm_guard_sig: Optional[str] = None
                try:
                    if cfg["llm_guard"]:
                        rvp.resolve_litert_model_path(rvp.LLM_GUARD_DEFAULT_MODEL)
                        llm_guard_sig = f"{rvp.LLM_GUARD_DEFAULT_MODEL}|default"

                        def _build_guard() -> Any:
                            g = rvp.LlmPiiGuard(
                                model=rvp.LLM_GUARD_DEFAULT_MODEL, try_gpu=use_gpu
                            )
                            guard_holder.append(g)
                            return g

                        guard_factory = _build_guard
                    raw_segments, entity_counts, metadata = rvp.process_video_frames_parallel(
                        video_path=video_path,
                        analyzer=analyzer,
                        entities=target_entities,
                        ocr_lang=ocr_lang,
                        padding_px=int(cfg["padding"]),
                        min_score=float(cfg["min_score"]),
                        sample_fps=float(cfg["sample_fps"]),
                        scene_threshold=float(cfg["scene_threshold"]),
                        no_sample=bool(cfg["no_sample"]),
                        workers=int(cfg.get("workers", 0)),
                        preview_frames=False,
                        preview_dir=Path("./debug_redactions"),
                        checkpoint_path=None,
                        resume=False,
                        ocr_scale=ocr_scale,
                        ocr_engine=ocr_engine,
                        use_cuda=rapidocr_cuda,
                        llm_guard=None,
                        llm_guard_factory=guard_factory,
                        llm_guard_sig=llm_guard_sig,
                        static_refresh_frames=int(cfg["static_refresh_frames"]),
                        static_mode=static_mode,
                        ocr_model=ocr_model,
                        redact_qr=bool(cfg["redact_qr"]),
                        redact_faces=bool(cfg["redact_faces"]),
                        on_progress=on_progress,
                    )
                    min_dur = (2.5 / max(metadata.fps, 1.0)) if cfg["no_sample"] else 0.0
                    pre_drop = rvp.merge_redaction_intervals(raw_segments, min_duration_sec=0.0)
                    merged_segments = (
                        rvp._drop_isolated_flicker(pre_drop, min_dur, 0.10)
                        if min_dur > 0.0
                        else pre_drop
                    )
                    return {
                        "merged_segments": merged_segments,
                        "entity_summary": dict(sorted(entity_counts.items())),
                        "metadata": metadata,
                        "ocr_lang": ocr_lang,
                        "use_cuda": rapidocr_cuda,
                        "llm_guard_summary": (
                            guard_holder[0].summary() if guard_holder else None
                        ),
                    }
                finally:
                    if guard_holder:
                        guard_holder[0].close()

            async for ev in _run_with_live_events(_real_ocr, self.name, _fmt, holder):
                yield ev

            state_delta = dict(holder.get("value") or {})
            ctx.session.state.update(state_delta)
            segs = state_delta.get("merged_segments") or []
            summary_text = (
                f"Video OCR complete: {len(segs)} merged redaction segment(s) | "
                f"entities={state_delta.get('entity_summary', {})}"
            )
            yield Event(
                author=self.name,
                actions=EventActions(state_delta=state_delta),
                content=genai_types.Content(
                    role="model", parts=[genai_types.Part(text=summary_text)]
                ),
            )
        finally:
            _signal_video_done()


class AudioPiiAgent(BaseAgent):
    """Runs native Gemma 4 E2B audio PII scanning (zero Whisper, zero transcripts stored)."""

    _hook: Optional[Callable[..., dict[str, Any]]] = PrivateAttr(default=None)

    def __init__(self, hook: Optional[Callable[..., dict[str, Any]]] = None, **kwargs: Any) -> None:
        super().__init__(name="audio_pii_agent", **kwargs)
        self._hook = hook

    async def _run_async_impl(self, ctx: InvocationContext) -> AsyncGenerator[Event, None]:
        if ctx.session.state.get("pipeline_abort"):
            return

        holder: dict[str, Any] = {}

        def _fmt(p: dict[str, Any]) -> tuple[str, dict[str, Any]]:
            idx = int(p.get("chunk_idx", 0)) + 1
            tot = int(p.get("total_chunks", 0))
            t0 = float(p.get("t_start", 0.0))
            t1 = float(p.get("t_end", 0.0))
            status = (
                f"FLAGGED {p.get('categories', [])}"
                if p.get("flagged")
                else "clean"
            )
            return (
                f"Audio chunk {idx}/{tot} [{t0:.2f}s-{t1:.2f}s]: {status}",
                {"audio_progress": dict(p)},
            )

        if self._hook is not None:
            async for ev in _run_with_live_events(
                lambda on_prog: _invoke_hook_with_progress(self._hook, (), on_prog),
                self.name,
                _fmt,
                holder,
            ):
                yield ev
            state_delta = dict(holder.get("value") or {})
            ctx.session.state.update(state_delta)
            yield Event(
                author=self.name,
                actions=EventActions(state_delta=state_delta),
                content=genai_types.Content(
                    role="model",
                    parts=[genai_types.Part(text="Native audio PII scan completed.")],
                ),
            )
            return

        try:
            cfg = ctx.session.state.get("config")
            if not cfg or not cfg.get("redact_audio") or cfg.get("mute_audio"):
                yield Event(
                    author=self.name,
                    content=genai_types.Content(
                        role="model",
                        parts=[
                            genai_types.Part(
                                text="Audio PII scan skipped (pass --redact-audio to enable)."
                            )
                        ],
                    ),
                )
                return

            if not cfg.get("effective_parallel_audio", True):
                gate = _VIDEO_DONE_EVENTS.get(ctx.session.id)
                if gate is not None and not gate.is_set():
                    yield Event(
                        author=self.name,
                        content=genai_types.Content(
                            role="model",
                            parts=[
                                genai_types.Part(
                                    text="Audio PII queued sequentially after Video OCR (--no-parallel-audio / benchmark verdict)."
                                )
                            ],
                        ),
                    )
                    await gate.wait()

            def _real_audio(on_progress: Callable[[dict[str, Any]], None]) -> dict[str, Any]:
                import shutil
                import redact_video_pii as rvp

                ff_exe = rvp.check_ffmpeg_available()
                try_gpu = bool(cfg.get("use_gpu", True)) and shutil.which("nvidia-smi") is not None
                rep = rvp.detect_audio_pii_with_gemma(
                    video_path=Path(cfg["input_video"]),
                    ffmpeg_exe=ff_exe,
                    model=rvp.LLM_GUARD_DEFAULT_MODEL,
                    try_gpu=try_gpu,
                    mode=rvp.AudioRedactMode(cfg["audio_redact_mode"]),
                    on_progress=on_progress,
                )
                return {"audio_report": rep}

            async for ev in _run_with_live_events(_real_audio, self.name, _fmt, holder):
                yield ev

            state_delta = dict(holder.get("value") or {})
            ctx.session.state.update(state_delta)
            ar = state_delta.get("audio_report")
            msg = (
                f"Audio PII complete: {len(ar.flagged_segments)} flagged segment(s) "
                f"across {ar.chunks_checked} chunk(s) ({ar.runtime})"
                if ar is not None
                else "Audio PII scan complete."
            )
            yield Event(
                author=self.name,
                actions=EventActions(state_delta=state_delta),
                content=genai_types.Content(role="model", parts=[genai_types.Part(text=msg)]),
            )
        finally:
            _VIDEO_DONE_EVENTS.pop(ctx.session.id, None)


class FfmpegRenderAgent(BaseAgent):
    """Renders the redacted MP4 and writes the privacy-safe audit report JSON."""

    _hook: Optional[Callable[..., dict[str, Any]]] = PrivateAttr(default=None)

    def __init__(
        self, hook: Optional[Callable[..., dict[str, Any]]] = None, **kwargs: Any
    ) -> None:
        super().__init__(name="ffmpeg_render_agent", **kwargs)
        self._hook = hook

    async def _run_async_impl(self, ctx: InvocationContext) -> AsyncGenerator[Event, None]:
        if ctx.session.state.get("pipeline_abort"):
            return

        holder: dict[str, Any] = {}

        def _fmt(p: dict[str, Any]) -> tuple[str, dict[str, Any]]:
            pct = int(p.get("percent", 0))
            return f"FFmpeg render: {pct}%", {"render_percent": pct}

        if self._hook is not None:
            snapshot = dict(ctx.session.state)
            async for ev in _run_with_live_events(
                lambda on_prog: _invoke_hook_with_progress(self._hook, (snapshot,), on_prog),
                self.name,
                _fmt,
                holder,
            ):
                yield ev
            state_delta = dict(holder.get("value") or {})
            ctx.session.state.update(state_delta)
            yield Event(
                author=self.name,
                actions=EventActions(state_delta=state_delta),
                content=genai_types.Content(
                    role="model",
                    parts=[genai_types.Part(text="FFmpeg rendering complete.")],
                ),
            )
            return

        cfg = ctx.session.state.get("config")
        metadata = ctx.session.state.get("metadata")
        if not cfg or metadata is None:
            return

        merged_segments = list(ctx.session.state.get("merged_segments") or [])
        audio_report = ctx.session.state.get("audio_report")
        entity_summary = dict(ctx.session.state.get("entity_summary") or {})
        ocr_lang = str(ctx.session.state.get("ocr_lang") or "ch+en")
        llm_guard_summary = ctx.session.state.get("llm_guard_summary")

        def _real_render(on_progress: Callable[[dict[str, Any]], None]) -> dict[str, Any]:
            import redact_video_pii as rvp

            input_video = Path(cfg["input_video"])
            output_video = input_video.with_name(f"{input_video.stem}_redacted.mp4")
            report_path = input_video.with_name(f"{input_video.stem}_redaction_report.json")
            ff_exe = rvp.check_ffmpeg_available()
            encoder = rvp.select_video_encoder(ff_exe) if bool(cfg.get("use_gpu", True)) else "libx264"
            rvp.render_redacted_video(
                ffmpeg_exe=ff_exe,
                input_video=input_video,
                output_video=output_video,
                segments=merged_segments,
                mode=rvp.RedactionMode.BOX,
                encoder=encoder,
                box_color=str(cfg["box_color"]),
                duration_sec=metadata.duration_sec,
                quality=int(cfg["cq"]),
                mute_audio=bool(cfg["mute_audio"]),
                audio_segments=audio_report.flagged_segments if audio_report else None,
                audio_mode=rvp.AudioRedactMode(cfg["audio_redact_mode"]),
                on_progress=on_progress,
            )
            metadata.output_file = str(output_video)
            report = rvp.AuditReport(
                generated_at_utc=datetime.now(timezone.utc).isoformat(),
                mode=rvp.RedactionMode.BOX,
                encoder=encoder,
                ocr_languages=ocr_lang,
                padding_px=int(cfg["padding"]),
                sample_fps=float(cfg["sample_fps"]),
                scene_threshold=float(cfg["scene_threshold"]),
                video=metadata,
                entity_summary=entity_summary,
                total_redaction_segments=len(merged_segments),
                segments=merged_segments,
                llm_guard=llm_guard_summary,
                vlm_verification=None,
                audio_redaction=audio_report,
            )
            report_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
            return {
                "output_video": str(output_video),
                "report_path": str(report_path),
                "encoder": encoder,
            }

        async for ev in _run_with_live_events(_real_render, self.name, _fmt, holder):
            yield ev

        state_delta = dict(holder.get("value") or {})
        ctx.session.state.update(state_delta)
        out_name = Path(state_delta.get("output_video", "")).name
        rep_name = Path(state_delta.get("report_path", "")).name
        yield Event(
            author=self.name,
            actions=EventActions(state_delta=state_delta),
            content=genai_types.Content(
                role="model",
                parts=[
                    genai_types.Part(
                        text=f"Rendered {out_name} ({state_delta.get('encoder', '')}) & wrote {rep_name}"
                    )
                ],
            ),
        )


class VlmQaAgent(BaseAgent):
    """Verifies redacted frames via local Gemma 4 Vision; escalates out of LoopAgent when clean."""

    _hook: Optional[Callable[..., Any]] = PrivateAttr(default=None)

    def __init__(
        self,
        hook: Optional[Callable[..., Any]] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(name="vlm_qa_agent", **kwargs)
        self._hook = hook

    async def _run_async_impl(self, ctx: InvocationContext) -> AsyncGenerator[Event, None]:
        if ctx.session.state.get("pipeline_abort"):
            yield Event(author=self.name, actions=EventActions(escalate=True))
            return

        holder: dict[str, Any] = {}

        def _fmt(p: dict[str, Any]) -> tuple[str, dict[str, Any]]:
            status = (
                f"FLAGGED {p.get('categories', [])}"
                if p.get("flagged")
                else "clean"
            )
            text = (
                f"VLM frame {p.get('checked', 0)}/{p.get('total', 0)} "
                f"({float(p.get('timestamp_sec', 0.0)):.3f}s): {status}"
            )
            return text, {"vlm_progress": dict(p)}

        iteration = int(ctx.session.state.get("self_heal_iter", 0)) + 1
        prev_flagged = ctx.session.state.get("flagged_frames") or []
        target_indices: Optional[list[int]] = None
        if iteration > 1 and prev_flagged:
            target_indices = [
                int(ff.frame_idx if hasattr(ff, "frame_idx") else ff["frame_idx"])
                for ff in prev_flagged
            ]

        if self._hook is not None:
            async for ev in _run_with_live_events(
                lambda on_prog: _invoke_hook_with_progress(
                    self._hook, (iteration, target_indices), on_prog
                ),
                self.name,
                _fmt,
                holder,
            ):
                yield ev
            vlm_report = holder.get("value")
            flagged = list(getattr(vlm_report, "flagged_frames", []) or [])
            state_delta: dict[str, Any] = {
                "self_heal_iter": iteration,
                "vlm_report": vlm_report,
                "flagged_frames": flagged,
            }
            ctx.session.state.update(state_delta)
            escalate = len(flagged) == 0
            status = "PASSED" if escalate else f"FLAGGED ({len(flagged)} frame(s))"
            yield Event(
                author=self.name,
                actions=EventActions(state_delta=state_delta, escalate=escalate),
                content=genai_types.Content(
                    role="model",
                    parts=[genai_types.Part(text=f"VLM QA iter {iteration}: {status}")],
                ),
            )
            return

        cfg = ctx.session.state.get("config")
        output_video = ctx.session.state.get("output_video")
        report_path = ctx.session.state.get("report_path")
        if not cfg or not output_video or (
            not cfg.get("self_heal") and not cfg.get("vlm_verify")
        ):
            yield Event(
                author=self.name,
                actions=EventActions(escalate=True),
                content=genai_types.Content(
                    role="model",
                    parts=[
                        genai_types.Part(
                            text="Local VLM QA skipped (pass --vlm-verify or --self-heal to enable)."
                        )
                    ],
                ),
            )
            return

        def _real_vlm(on_progress: Callable[[dict[str, Any]], None]):
            import shutil
            import redact_video_pii as rvp

            try_gpu = bool(cfg.get("use_gpu", True)) and shutil.which("nvidia-smi") is not None
            rep = rvp.verify_video_with_local_vlm(
                video_path=Path(output_video),
                model=rvp.LLM_GUARD_DEFAULT_MODEL,
                try_gpu=try_gpu,
                mode=rvp.VlmVerifyMode(cfg["vlm_verify_mode"]),
                sample_fps=float(cfg["vlm_verify_fps"]),
                scene_threshold=float(cfg["scene_threshold"]),
                static_refresh_frames=int(cfg["static_refresh_frames"]),
                redact_faces=bool(cfg["redact_faces"]),
                frame_indices=target_indices if iteration > 1 else None,
                on_progress=on_progress,
            )
            if report_path and Path(report_path).is_file():
                existing = rvp.AuditReport.model_validate_json(
                    Path(report_path).read_text(encoding="utf-8")
                )
                existing.vlm_verification = rep
                Path(report_path).write_text(existing.model_dump_json(indent=2), encoding="utf-8")
            return rep

        async for ev in _run_with_live_events(_real_vlm, self.name, _fmt, holder):
            yield ev

        vlm_report = holder.get("value")
        flagged = list(getattr(vlm_report, "flagged_frames", []) or [])
        state_delta = {
            "self_heal_iter": iteration,
            "vlm_report": vlm_report,
            "flagged_frames": flagged,
        }
        ctx.session.state.update(state_delta)
        escalate = (len(flagged) == 0) or (not cfg.get("self_heal"))
        status = "PASSED" if len(flagged) == 0 else f"FLAGGED ({len(flagged)} frame(s))"
        yield Event(
            author=self.name,
            actions=EventActions(state_delta=state_delta, escalate=escalate),
            content=genai_types.Content(
                role="model",
                parts=[genai_types.Part(text=f"VLM QA iter {iteration}: {status}")],
            ),
        )


class RedactionRefinerAgent(BaseAgent):
    """Patches flagged frames using 2.0x high-sensitivity OCR and re-renders via FFmpeg."""

    _hook: Optional[Callable[[list[Any]], dict[str, Any]]] = PrivateAttr(default=None)

    def __init__(
        self, hook: Optional[Callable[[list[Any]], dict[str, Any]]] = None, **kwargs: Any
    ) -> None:
        super().__init__(name="redaction_refiner_agent", **kwargs)
        self._hook = hook

    async def _run_async_impl(self, ctx: InvocationContext) -> AsyncGenerator[Event, None]:
        if ctx.session.state.get("pipeline_abort"):
            yield Event(author=self.name, actions=EventActions(escalate=True))
            return

        flagged = list(ctx.session.state.get("flagged_frames") or [])
        if not flagged:
            yield Event(
                author=self.name,
                actions=EventActions(escalate=True),
                content=genai_types.Content(
                    role="model",
                    parts=[genai_types.Part(text="No flagged frames to refine; exiting loop.")],
                ),
            )
            return

        if self._hook is not None:
            result = await asyncio.to_thread(self._hook, flagged)
        else:
            cfg = ctx.session.state.get("config")
            output_video = ctx.session.state.get("output_video")
            report_path = ctx.session.state.get("report_path")
            if not cfg or not cfg.get("self_heal") or not output_video or not report_path:
                yield Event(
                    author=self.name,
                    actions=EventActions(escalate=True),
                    content=genai_types.Content(
                        role="model",
                        parts=[genai_types.Part(text="Self-heal refinement disabled; exiting loop.")],
                    ),
                )
                return

            def _real_refine() -> dict[str, Any]:
                import redact_video_pii as rvp

                ff_exe = rvp.check_ffmpeg_available()
                encoder = str(ctx.session.state.get("encoder") or rvp.select_video_encoder(ff_exe))
                return rvp.refine_flagged_frames_and_rerender(
                    input_video=Path(cfg["input_video"]),
                    output_video=Path(output_video),
                    report_path=Path(report_path),
                    flagged_frames=flagged,
                    ocr_lang=str(ctx.session.state.get("ocr_lang") or "ch+en"),
                    ocr_engine=rvp.OcrEngine(cfg["ocr_engine"]),
                    ocr_model=rvp.OcrModel(cfg["ocr_model"]),
                    use_cuda=bool(ctx.session.state.get("use_cuda", False)),
                    padding_px=int(cfg["padding"]),
                    ffmpeg_exe=ff_exe,
                    encoder=encoder,
                    box_color=str(cfg["box_color"]),
                    quality=int(cfg["cq"]),
                    mute_audio=bool(cfg["mute_audio"]),
                    audio_mode=rvp.AudioRedactMode(cfg["audio_redact_mode"]),
                    redact_qr=bool(cfg["redact_qr"]),
                    redact_faces=bool(cfg["redact_faces"]),
                    include_person=not cfg["no_person"],
                )

            result = await asyncio.to_thread(_real_refine)

        new_boxes = int(result.get("new_boxes", 0))
        rerendered = bool(result.get("rerendered", False))
        summary = _refine_summary_tool.func(
            frames_flagged=len(flagged),
            new_boxes_found=new_boxes,
            rerendered=rerendered,
        )
        state_delta = {"last_refinement": summary}
        ctx.session.state.update(state_delta)
        escalate = new_boxes <= 0
        yield Event(
            author=self.name,
            actions=EventActions(state_delta=state_delta, escalate=escalate),
            content=genai_types.Content(
                role="model",
                parts=[
                    genai_types.Part(
                        text=(
                            f"Refined {len(flagged)} flagged frame(s): "
                            f"{new_boxes} new box(es), rerendered={rerendered}"
                        )
                    )
                ],
            ),
        )


def build_redaction_workflow(
    *,
    parallel_audio: bool = True,
    redact_audio: bool = True,
    self_heal: bool = True,
    max_iters: int = 2,
    skip_scan_and_render: bool = False,
    include_intake: Optional[bool] = None,
    hooks: Optional[dict[str, Any]] = None,
) -> SequentialAgent:
    """
    Build the idiomatic Google ADK multi-agent video PII redaction workflow:
      SequentialAgent(
        [intake_config_agent (when real adk web mode),
         multimodal_scan_stage (ParallelAgent or single branch),
         ffmpeg_render_agent,
         self_heal_verify_loop (LoopAgent: vlm_qa_agent -> redaction_refiner_agent)]
      )
    """
    hk = hooks or {}
    sub_agents: list[BaseAgent] = []

    use_intake = (not skip_scan_and_render and hooks is None) if include_intake is None else include_intake
    if use_intake:
        sub_agents.append(IntakeConfigAgent())

    if not skip_scan_and_render:
        ocr_agent = VideoOcrGuardAgent(hook=hk.get("ocr_fn"))
        if parallel_audio and redact_audio:
            audio_agent = AudioPiiAgent(hook=hk.get("audio_fn"))
            scan_stage: BaseAgent = ParallelAgent(
                name="multimodal_scan_stage",
                sub_agents=[ocr_agent, audio_agent],
            )
        else:
            scan_stage = ocr_agent
        sub_agents.append(scan_stage)
        sub_agents.append(FfmpegRenderAgent(hook=hk.get("render_fn")))

    if self_heal:
        qa_agent = VlmQaAgent(hook=hk.get("vlm_fn"))
        refiner_agent = RedactionRefinerAgent(hook=hk.get("refine_fn"))
        loop_stage = LoopAgent(
            name="self_heal_verify_loop",
            max_iterations=max(1, int(max_iters)),
            sub_agents=[qa_agent, refiner_agent],
        )
        sub_agents.append(loop_stage)

    return SequentialAgent(
        name="video_pii_redaction_workflow",
        sub_agents=sub_agents,
    )


def run_workflow_sync(
    *,
    parallel_audio: bool = True,
    redact_audio: bool = True,
    self_heal: bool = False,
    max_iters: int = 2,
    skip_scan_and_render: bool = False,
    hooks: Optional[dict[str, Any]] = None,
    initial_state: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Execute the ADK multi-agent workflow synchronously and return final session state."""
    workflow = build_redaction_workflow(
        parallel_audio=parallel_audio,
        redact_audio=redact_audio,
        self_heal=self_heal,
        max_iters=max_iters,
        skip_scan_and_render=skip_scan_and_render,
        hooks=hooks,
    )

    async def _exec() -> dict[str, Any]:
        runner = InMemoryRunner(agent=workflow, app_name="video_pii_adk_workflow")
        session = await runner.session_service.create_session(
            app_name=runner.app_name,
            user_id="local",
            state=dict(initial_state or {}),
        )
        try:
            async for _event in runner.run_async(
                user_id="local",
                session_id=session.id,
                new_message=genai_types.Content(
                    role="user",
                    parts=[genai_types.Part(text="Run local video PII redaction workflow.")],
                ),
            ):
                pass
            refreshed = await runner.session_service.get_session(
                app_name=runner.app_name, user_id="local", session_id=session.id
            )
            return dict(refreshed.state) if refreshed is not None else {}
        finally:
            await runner.session_service.delete_session(
                app_name=runner.app_name, user_id="local", session_id=session.id
            )

    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(_exec())
    finally:
        loop.close()


# Exported for `adk web` discovery (lightweight — zero heavy model loads at import time)
root_agent = build_redaction_workflow(
    parallel_audio=True,
    redact_audio=True,
    self_heal=True,
    max_iters=2,
)
