from __future__ import annotations

import asyncio
from typing import Any, AsyncGenerator, Callable, Optional

from google.adk.agents import BaseAgent, LoopAgent, ParallelAgent, SequentialAgent
from google.adk.agents.invocation_context import InvocationContext
from google.adk.events import Event, EventActions
from google.adk.runners import InMemoryRunner
from google.adk.tools import FunctionTool
from google.genai import types as genai_types
from pydantic import PrivateAttr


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


class VideoOcrGuardAgent(BaseAgent):
    """Runs frame streaming, OCR, Presidio analysis, and optional Gemma 4 Text Guard."""

    _hook: Optional[Callable[[], dict[str, Any]]] = PrivateAttr(default=None)

    def __init__(self, hook: Optional[Callable[[], dict[str, Any]]] = None, **kwargs: Any) -> None:
        super().__init__(name="video_ocr_guard_agent", **kwargs)
        self._hook = hook

    async def _run_async_impl(self, ctx: InvocationContext) -> AsyncGenerator[Event, None]:
        if self._hook is None:
            msg = "video_ocr_guard_agent ready (provide session.state['input_video'] or hooks)."
            yield Event(
                author=self.name,
                content=genai_types.Content(role="model", parts=[genai_types.Part(text=msg)]),
            )
            return
        result = await asyncio.to_thread(self._hook)
        state_delta = dict(result) if isinstance(result, dict) else {}
        ctx.session.state.update(state_delta)
        yield Event(
            author=self.name,
            actions=EventActions(state_delta=state_delta),
            content=genai_types.Content(
                role="model",
                parts=[genai_types.Part(text="Video OCR + Presidio + Guard scan completed.")],
            ),
        )


class AudioPiiAgent(BaseAgent):
    """Runs native Gemma 4 E2B audio PII scanning (zero Whisper, zero transcripts stored)."""

    _hook: Optional[Callable[[], dict[str, Any]]] = PrivateAttr(default=None)

    def __init__(self, hook: Optional[Callable[[], dict[str, Any]]] = None, **kwargs: Any) -> None:
        super().__init__(name="audio_pii_agent", **kwargs)
        self._hook = hook

    async def _run_async_impl(self, ctx: InvocationContext) -> AsyncGenerator[Event, None]:
        if self._hook is None:
            msg = "audio_pii_agent ready (runs Gemma 4 native audio PII detection)."
            yield Event(
                author=self.name,
                content=genai_types.Content(role="model", parts=[genai_types.Part(text=msg)]),
            )
            return
        result = await asyncio.to_thread(self._hook)
        state_delta = dict(result) if isinstance(result, dict) else {}
        ctx.session.state.update(state_delta)
        yield Event(
            author=self.name,
            actions=EventActions(state_delta=state_delta),
            content=genai_types.Content(
                role="model",
                parts=[genai_types.Part(text="Native audio PII scan completed.")],
            ),
        )


class FfmpegRenderAgent(BaseAgent):
    """Renders the redacted MP4 and writes the privacy-safe audit report JSON."""

    _hook: Optional[Callable[[dict[str, Any]], dict[str, Any]]] = PrivateAttr(default=None)

    def __init__(
        self, hook: Optional[Callable[[dict[str, Any]], dict[str, Any]]] = None, **kwargs: Any
    ) -> None:
        super().__init__(name="ffmpeg_render_agent", **kwargs)
        self._hook = hook

    async def _run_async_impl(self, ctx: InvocationContext) -> AsyncGenerator[Event, None]:
        if self._hook is None:
            msg = "ffmpeg_render_agent ready (renders solid #111111 drawbox redactions)."
            yield Event(
                author=self.name,
                content=genai_types.Content(role="model", parts=[genai_types.Part(text=msg)]),
            )
            return
        result = await asyncio.to_thread(self._hook, dict(ctx.session.state))
        state_delta = dict(result) if isinstance(result, dict) else {}
        ctx.session.state.update(state_delta)
        yield Event(
            author=self.name,
            actions=EventActions(state_delta=state_delta),
            content=genai_types.Content(
                role="model",
                parts=[genai_types.Part(text="FFmpeg rendering complete.")],
            ),
        )


class VlmQaAgent(BaseAgent):
    """Verifies redacted frames via local Gemma 4 Vision; escalates out of LoopAgent when clean."""

    _hook: Optional[Callable[[int, Optional[list[int]]], Any]] = PrivateAttr(default=None)

    def __init__(
        self,
        hook: Optional[Callable[[int, Optional[list[int]]], Any]] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(name="vlm_qa_agent", **kwargs)
        self._hook = hook

    async def _run_async_impl(self, ctx: InvocationContext) -> AsyncGenerator[Event, None]:
        if self._hook is None:
            msg = "vlm_qa_agent ready (local Gemma 4 Vision verification)."
            yield Event(
                author=self.name,
                actions=EventActions(escalate=True),
                content=genai_types.Content(role="model", parts=[genai_types.Part(text=msg)]),
            )
            return

        iteration = int(ctx.session.state.get("self_heal_iter", 0)) + 1
        prev_flagged = ctx.session.state.get("flagged_frames") or []
        target_indices: Optional[list[int]] = None
        if iteration > 1 and prev_flagged:
            target_indices = [
                int(ff.frame_idx if hasattr(ff, "frame_idx") else ff["frame_idx"])
                for ff in prev_flagged
            ]
        vlm_report = await asyncio.to_thread(self._hook, iteration, target_indices)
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


class RedactionRefinerAgent(BaseAgent):
    """Patches flagged frames using 2.0x high-sensitivity OCR and re-renders via FFmpeg."""

    _hook: Optional[Callable[[list[Any]], dict[str, Any]]] = PrivateAttr(default=None)

    def __init__(
        self, hook: Optional[Callable[[list[Any]], dict[str, Any]]] = None, **kwargs: Any
    ) -> None:
        super().__init__(name="redaction_refiner_agent", **kwargs)
        self._hook = hook

    async def _run_async_impl(self, ctx: InvocationContext) -> AsyncGenerator[Event, None]:
        flagged = list(ctx.session.state.get("flagged_frames") or [])
        if self._hook is None or not flagged:
            yield Event(
                author=self.name,
                actions=EventActions(escalate=True),
                content=genai_types.Content(
                    role="model",
                    parts=[genai_types.Part(text="No flagged frames to refine; exiting loop.")],
                ),
            )
            return

        result = await asyncio.to_thread(self._hook, flagged)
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
    hooks: Optional[dict[str, Any]] = None,
) -> SequentialAgent:
    """
    Build the idiomatic Google ADK multi-agent video PII redaction workflow:
      SequentialAgent(
        [multimodal_scan_stage (ParallelAgent or single branch),
         ffmpeg_render_agent,
         self_heal_verify_loop (LoopAgent: vlm_qa_agent -> redaction_refiner_agent)]
      )
    """
    hk = hooks or {}
    sub_agents: list[BaseAgent] = []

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
