from __future__ import annotations

import json
import os
import pathlib
import sys
import tempfile
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import redact_video_pii as rvp  # noqa: E402


class TestAdkCallbacksAndParallelBenchmark(unittest.TestCase):
    def test_adk_before_and_after_model_callbacks(self) -> None:
        from google.adk.models.llm_request import LlmRequest
        from google.adk.models.llm_response import LlmResponse
        from google.genai import types as genai_types

        stats: dict[str, int] = {
            "model_calls": 0,
            "cache_short_circuits": 0,
            "responses_validated": 0,
            "parse_failures": 0,
        }
        cache: dict[str, str] = {}
        before_cb, after_cb = rvp._make_adk_model_callbacks(
            stats=stats,
            cache_dict=cache,
            response_model_cls=rvp._GuardOutput,
        )

        # 1. Remote URL is blocked immediately by offline-only policy
        remote_req = LlmRequest(
            model="https://example.com/v1/generate",
            contents=[genai_types.Content(role="user", parts=[genai_types.Part(text="1: test")])],
        )
        with self.assertRaises(RuntimeError) as ctx:
            before_cb(None, remote_req)
        self.assertIn("Offline-only policy violation", str(ctx.exception))

        # 2. Local request misses cache first, then hits cache (short-circuiting LiteRT-LM)
        local_req = LlmRequest(
            model="gemma-4-E2B-it",
            contents=[genai_types.Content(role="user", parts=[genai_types.Part(text="1: Alex")])],
        )
        self.assertIsNone(before_cb(None, local_req))
        self.assertEqual(stats["model_calls"], 1)
        self.assertEqual(stats["cache_short_circuits"], 0)

        cache_key = rvp._extract_llm_request_cache_key(local_req)
        self.assertIsNotNone(cache_key)
        self.assertNotIn("Alex", cache_key)
        cached_json = '{"findings":[{"line":1,"text":"Alex"}]}'
        cache[cache_key] = cached_json

        short_resp = before_cb(None, local_req)
        self.assertIsNotNone(short_resp)
        self.assertEqual(short_resp.content.parts[0].text, cached_json)
        self.assertEqual(stats["cache_short_circuits"], 1)

        # 3. after_model_callback tracks valid JSON vs parse failures
        good_resp = LlmResponse(
            content=genai_types.Content(role="model", parts=[genai_types.Part(text=cached_json)])
        )
        bad_resp = LlmResponse(
            content=genai_types.Content(role="model", parts=[genai_types.Part(text="not json")])
        )
        after_cb(None, good_resp)
        after_cb(None, bad_resp)
        self.assertEqual(stats["responses_validated"], 1)
        self.assertEqual(stats["parse_failures"], 1)

    def test_benchmark_parallel_probe_caches_and_handles_failure(self) -> None:
        from typer.testing import CliRunner

        runner = CliRunner()

        with tempfile.TemporaryDirectory() as td:
            clip = pathlib.Path(td) / "private_clip_name.mp4"
            cache_file = pathlib.Path(td) / "hw_cache.json"
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            vw = cv2.VideoWriter(str(clip), fourcc, 10.0, (320, 180))
            for _ in range(10):
                vw.write(np.full((180, 320, 3), 240, dtype=np.uint8))
            vw.release()

            # Case 1: Successful parallel speedup gets cached (zero paths/PII)
            par_calls = 0

            def _fake_par(**kwargs):
                nonlocal par_calls
                par_calls += 1
                return {
                    "seq_ms": 1000.0,
                    "par_ms": 620.0,
                    "speedup": 1.613,
                    "parallel_supported": True,
                    "audio_runtime": "litert-lm (gpu/gpu)",
                    "ocr_tier": "mobile",
                    "error_type": None,
                }

            with (
                patch.dict(os.environ, {"VIDEO_PII_BENCHMARK_CACHE": str(cache_file)}),
                patch.object(rvp, "probe_rapidocr_cuda", return_value=False),
                patch.object(rvp, "check_ffmpeg_available", return_value="ffmpeg"),
                patch.object(rvp, "_benchmark_parallel_ocr_audio", side_effect=_fake_par),
            ):
                res1 = runner.invoke(
                    rvp.app,
                    [str(clip), "--benchmark", "--benchmark-models", "parallel"],
                    env={"COLUMNS": "160"},
                )
                self.assertEqual(res1.exit_code, 0, res1.output)
                self.assertEqual(par_calls, 1)
                self.assertIn("SUPPORTED", res1.output)
                self.assertIn("1.61x speedup", res1.output)

                raw_cache = cache_file.read_text(encoding="utf-8")
                self.assertNotIn("private_clip_name", raw_cache)
                self.assertIn("__parallel_ocr_audio__", raw_cache)

                # Cache hit skips re-measuring
                res2 = runner.invoke(
                    rvp.app,
                    [str(clip), "--benchmark", "--benchmark-models", "parallel"],
                    env={"COLUMNS": "160"},
                )
                self.assertEqual(res2.exit_code, 0, res2.output)
                self.assertEqual(par_calls, 1)
                self.assertIn("(cached)", res2.output)

            # Case 2: Concurrent failure inside _benchmark_parallel_ocr_audio sets parallel_supported=False
            class FakeConv:
                def send_message(self, msg, response_format=None):
                    return {"content": [{"text": '{"has_pii": false, "categories": []}'}]}

                def close(self):
                    pass

            class FakeAudioEngine:
                def create_conversation(self, **kwargs):
                    return FakeConv()

                def close(self):
                    pass

            fake_lm = SimpleNamespace(
                ResponseFormat=SimpleNamespace(json=lambda s: s),
                SamplerConfig=lambda **kw: kw,
                Contents=lambda items: items,
                Content=SimpleNamespace(AudioBytes=lambda b: b, Text=lambda t: t),
            )
            call_n = {"ocr": 0}

            def _flaky_ocr(_img):
                call_n["ocr"] += 1
                # Succeed during warm-up (1) and sequential pair (2,3), fail during parallel (4+)
                if call_n["ocr"] >= 4:
                    raise RuntimeError("simulated OOM contention")
                return None

            frames = [np.zeros((180, 320, 3), dtype=np.uint8) for _ in range(3)]
            with (
                patch.object(rvp, "_has_rapidocr_v3", return_value=True),
                patch.object(rvp, "_build_rapidocr_v3", return_value=_flaky_ocr),
                patch.object(
                    rvp,
                    "_build_litert_audio_engine",
                    return_value=(FakeAudioEngine(), "litert-lm (gpu/gpu)", fake_lm),
                ),
                patch.object(
                    rvp,
                    "_extract_audio_chunk_wav_bytes",
                    return_value=rvp._pcm16_to_wav_bytes(np.zeros(48000, dtype=np.int16)),
                ),
                patch.object(rvp, "resolve_litert_model_path", return_value=pathlib.Path("fake.litertlm")),
            ):
                fail_rec = rvp._benchmark_parallel_ocr_audio(
                    video_path=clip,
                    sample_frames=frames,
                    duration_sec=1.0,
                    ffmpeg_exe="ffmpeg",
                    use_gpu=False,
                    has_v3=True,
                    cuda_ok=False,
                    llm_guard_model="gemma-4-E2B-it",
                )
            self.assertFalse(fail_rec["parallel_supported"])
            self.assertEqual(fail_rec["error_type"], "RuntimeError")


class TestAdkMultiAgentWorkflowAndEval(unittest.TestCase):
    def test_adk_root_agent_structure_and_parallel_workflow(self) -> None:
        from google.adk.agents import LoopAgent, ParallelAgent, SequentialAgent

        import adk_redactor
        from adk_redactor.agent import root_agent, run_workflow_sync

        self.assertIs(adk_redactor.root_agent, root_agent)
        self.assertIsInstance(root_agent, SequentialAgent)
        self.assertEqual(root_agent.name, "video_pii_redaction_workflow")
        self.assertEqual(len(root_agent.sub_agents), 4)
        self.assertEqual(root_agent.sub_agents[0].name, "intake_config_agent")
        self.assertIsInstance(root_agent.sub_agents[1], ParallelAgent)
        self.assertEqual(root_agent.sub_agents[1].name, "multimodal_scan_stage")
        self.assertEqual(
            [a.name for a in root_agent.sub_agents[1].sub_agents],
            ["video_ocr_guard_agent", "audio_pii_agent"],
        )
        self.assertEqual(root_agent.sub_agents[2].name, "ffmpeg_render_agent")
        self.assertIsInstance(root_agent.sub_agents[3], LoopAgent)
        self.assertEqual(root_agent.sub_agents[3].name, "self_heal_verify_loop")
        self.assertEqual(
            [a.name for a in root_agent.sub_agents[3].sub_agents],
            ["vlm_qa_agent", "redaction_refiner_agent"],
        )

        # Verify ParallelAgent truly executes OCR and Audio hooks concurrently
        barrier = threading.Barrier(2, timeout=2.0)

        def _ocr_hook():
            barrier.wait()
            time.sleep(0.02)
            return {"ocr_done": True}

        def _audio_hook():
            barrier.wait()
            time.sleep(0.02)
            return {"audio_done": True}

        state = run_workflow_sync(
            parallel_audio=True,
            redact_audio=True,
            self_heal=False,
            hooks={
                "ocr_fn": _ocr_hook,
                "audio_fn": _audio_hook,
                "render_fn": lambda st: {"rendered": bool(st.get("ocr_done") and st.get("audio_done"))},
            },
        )
        self.assertTrue(state["ocr_done"])
        self.assertTrue(state["audio_done"])
        self.assertTrue(state["rendered"])

    def test_self_heal_loop_agent_patches_flagged_frame_and_exits(self) -> None:
        from adk_redactor.agent import run_workflow_sync

        vlm_calls: list[tuple[int, object]] = []
        refine_calls: list[list[int]] = []

        def _mock_vlm(iteration: int, target_indices):
            vlm_calls.append((iteration, target_indices))
            if iteration == 1:
                return rvp.VlmVerificationReport(
                    model="gemma-4-E2B-it",
                    runtime="litert-lm (gpu/gpu)",
                    mode="keyframes",
                    frames_checked=5,
                    total_frames=50,
                    passed=False,
                    flagged_frames=[
                        rvp.VlmFlaggedFrame(
                            frame_idx=12, timestamp_sec=1.2, categories=["email_address"]
                        )
                    ],
                )
            return rvp.VlmVerificationReport(
                model="gemma-4-E2B-it",
                runtime="litert-lm (gpu/gpu)",
                mode="keyframes",
                frames_checked=1,
                total_frames=50,
                passed=True,
                flagged_frames=[],
            )

        def _mock_refine(flagged_list):
            refine_calls.append([ff.frame_idx for ff in flagged_list])
            return {"new_boxes": 2, "frames_inspected": 3, "rerendered": True}

        state = run_workflow_sync(
            parallel_audio=False,
            redact_audio=False,
            self_heal=True,
            max_iters=4,
            skip_scan_and_render=True,
            hooks={"vlm_fn": _mock_vlm, "refine_fn": _mock_refine},
        )
        self.assertEqual(vlm_calls, [(1, None), (2, [12])])
        self.assertEqual(refine_calls, [[12]])
        self.assertTrue(state["vlm_report"].passed)
        self.assertEqual(state["self_heal_iter"], 2)
        self.assertEqual(state["last_refinement"]["new_boxes_found"], 2)
        self.assertTrue(state["last_refinement"]["rerendered"])

    def test_evalset_validates_with_google_adk_schema(self) -> None:
        from google.adk.evaluation.eval_set import EvalSet

        eval_path = ROOT / "evals" / "pii_guard.evalset.json"
        self.assertTrue(eval_path.is_file(), f"Missing {eval_path}")
        raw = eval_path.read_text(encoding="utf-8")
        eval_set = EvalSet.model_validate_json(raw)
        self.assertEqual(eval_set.eval_set_id, "video_pii_guard_synthetic_v1")
        self.assertGreaterEqual(len(eval_set.eval_cases), 5)
        eval_ids = {c.eval_id for c in eval_set.eval_cases}
        self.assertIn("hkid_and_vtc_student_id", eval_ids)
        self.assertIn("dark_mode_secrets_and_env_passwords", eval_ids)
        self.assertIn("negative_controls_must_stay_readable", eval_ids)

    def test_adk_root_agent_streams_live_events_end_to_end_without_hooks(self) -> None:
        import asyncio
        from PIL import Image, ImageDraw, ImageFont
        from google.adk.runners import InMemoryRunner
        from google.genai import types as genai_types
        from adk_redactor.agent import root_agent

        fake_email = "alex.demo@example.edu.hk"

        def _font(size: int):
            for c in (r"C:\Windows\Fonts\arial.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
                if pathlib.Path(c).is_file():
                    return ImageFont.truetype(c, size)
            return ImageFont.load_default()

        img = Image.new("RGB", (960, 540), (248, 250, 252))
        draw = ImageDraw.Draw(img)
        font = _font(32)
        bbox = draw.textbbox((80, 180), f"Email: {fake_email}", font=font)
        draw.text((80, 180), f"Email: {fake_email}", fill=(15, 23, 42), font=font)
        frame_bgr = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)

        with tempfile.TemporaryDirectory() as td:
            td_path = pathlib.Path(td)
            in_mp4 = td_path / "live_stream_demo.mp4"
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            vw = cv2.VideoWriter(str(in_mp4), fourcc, 10.0, (960, 540))
            for _ in range(4):
                vw.write(frame_bgr)
            vw.release()

            async def _run():
                runner = InMemoryRunner(agent=root_agent, app_name="video_pii_live_test")
                session = await runner.session_service.create_session(
                    app_name=runner.app_name, user_id="local"
                )
                events: list[tuple[str, str]] = []
                prompt = f'"{in_mp4}" --ocr-model mobile --no-sample --static-mode off'
                try:
                    async for ev in runner.run_async(
                        user_id="local",
                        session_id=session.id,
                        new_message=genai_types.Content(
                            role="user", parts=[genai_types.Part(text=prompt)]
                        ),
                    ):
                        txt = ""
                        if ev.content and ev.content.parts:
                            txt = "".join(p.text or "" for p in ev.content.parts)
                        events.append((ev.author, txt))
                    refreshed = await runner.session_service.get_session(
                        app_name=runner.app_name, user_id="local", session_id=session.id
                    )
                    return events, dict(refreshed.state) if refreshed else {}
                finally:
                    await runner.session_service.delete_session(
                        app_name=runner.app_name, user_id="local", session_id=session.id
                    )

            events, final_state = asyncio.run(_run())
            authors = [a for a, _ in events]
            for expected_author in (
                "intake_config_agent",
                "video_ocr_guard_agent",
                "audio_pii_agent",
                "ffmpeg_render_agent",
                "vlm_qa_agent",
            ):
                self.assertIn(expected_author, authors, f"Missing {expected_author} in {authors}")

            ocr_progress_events = [
                txt
                for a, txt in events
                if a == "video_ocr_guard_agent" and txt.startswith("Video OCR") and "frames |" in txt
            ]
            self.assertGreaterEqual(len(ocr_progress_events), 4)
            render_progress_events = [
                txt for a, txt in events if a == "ffmpeg_render_agent" and "FFmpeg render:" in txt
            ]
            self.assertGreaterEqual(len(render_progress_events), 1)

            # Verify zero raw PII leaked into ANY Event text or session state
            for _author, txt in events:
                self.assertNotIn(fake_email, txt)
            self.assertNotIn(fake_email, str(final_state))

            out_mp4 = td_path / "live_stream_demo_redacted.mp4"
            out_report = td_path / "live_stream_demo_redaction_report.json"
            self.assertTrue(out_mp4.is_file() and out_mp4.stat().st_size > 0)
            self.assertTrue(out_report.is_file())
            rep_data = json.loads(out_report.read_text(encoding="utf-8"))
            self.assertGreaterEqual(rep_data["entity_summary"].get("EMAIL_ADDRESS", 0), 1)
            self.assertNotIn(fake_email, out_report.read_text(encoding="utf-8"))

            # Verify pixels inside the email box in output MP4 turned solid black
            cap = cv2.VideoCapture(str(out_mp4))
            cap.set(cv2.CAP_PROP_POS_FRAMES, 1)
            ret, out_frame = cap.read()
            cap.release()
            self.assertTrue(ret and out_frame is not None)
            x1 = max(bbox[0] + 120, 0)
            x2 = min(bbox[2] - 8, 960)
            y1 = max(bbox[1] + 4, 0)
            y2 = min(bbox[3] - 4, 540)
            roi = out_frame[y1:y2, x1:x2]
            self.assertLess(float(np.mean(roi)), 25.0)

    def test_vlm_and_audio_agents_stream_per_frame_and_per_chunk_events(self) -> None:
        import asyncio
        from google.adk.runners import InMemoryRunner
        from google.genai import types as genai_types
        from adk_redactor.agent import AudioPiiAgent, VlmQaAgent

        def _audio_hook(on_progress=None):
            for idx in range(4):
                if on_progress is not None:
                    on_progress(
                        {
                            "stage": "audio_pii",
                            "chunk_idx": idx,
                            "total_chunks": 4,
                            "t_start": float(idx * 2),
                            "t_end": float(idx * 2 + 2),
                            "flagged": idx == 1,
                            "categories": ["email_address"] if idx == 1 else [],
                        }
                    )
            return {"audio_done": True}

        def _vlm_hook(iteration, target_indices, on_progress=None):
            for i in range(5):
                if on_progress is not None:
                    on_progress(
                        {
                            "stage": "vlm_qa",
                            "checked": i + 1,
                            "total": 5,
                            "frame_idx": i * 10,
                            "timestamp_sec": float(i),
                            "flagged": False,
                            "categories": [],
                        }
                    )
            return rvp.VlmVerificationReport(
                model="gemma-4-E2B-it",
                runtime="litert-lm (gpu/gpu)",
                mode="keyframes",
                frames_checked=5,
                total_frames=50,
                passed=True,
                flagged_frames=[],
            )

        async def _collect(agent):
            runner = InMemoryRunner(agent=agent, app_name="stream_unit_test")
            session = await runner.session_service.create_session(
                app_name=runner.app_name, user_id="local"
            )
            texts: list[str] = []
            try:
                async for ev in runner.run_async(
                    user_id="local",
                    session_id=session.id,
                    new_message=genai_types.Content(
                        role="user", parts=[genai_types.Part(text="start")]
                    ),
                ):
                    if ev.content and ev.content.parts:
                        texts.append("".join(p.text or "" for p in ev.content.parts))
                return texts
            finally:
                await runner.session_service.delete_session(
                    app_name=runner.app_name, user_id="local", session_id=session.id
                )

        audio_texts = asyncio.run(_collect(AudioPiiAgent(hook=_audio_hook)))
        vlm_texts = asyncio.run(_collect(VlmQaAgent(hook=_vlm_hook)))
        self.assertGreaterEqual(sum("Audio chunk " in t for t in audio_texts), 4)
        self.assertGreaterEqual(sum("VLM frame " in t for t in vlm_texts), 5)

    def test_adk_parallel_settings_workers_no_gpu_and_sequential_gating(self) -> None:
        import asyncio
        from google.adk.runners import InMemoryRunner
        from google.genai import types as genai_types
        from adk_redactor.agent import _parse_adk_chat_command, root_agent

        with tempfile.TemporaryDirectory() as td:
            clip = pathlib.Path(td) / "seq_gate.mp4"
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            vw = cv2.VideoWriter(str(clip), fourcc, 10.0, (160, 90))
            for _ in range(3):
                vw.write(np.zeros((90, 160, 3), dtype=np.uint8))
            vw.release()

            # 1. Verify chat parser handles --workers, --no-gpu, --no-parallel-audio
            parsed = _parse_adk_chat_command(
                f'"{clip}" --workers 4 --no-gpu --no-parallel-audio --redact-audio'
            )
            self.assertIsNotNone(parsed)
            self.assertEqual(parsed["workers"], 4)
            self.assertFalse(parsed["use_gpu"])
            self.assertFalse(parsed["parallel_audio"])
            self.assertTrue(parsed["redact_audio"])

            # 2. Verify sequential gating: AudioPiiAgent waits until VideoOcrGuardAgent finishes
            timestamps: dict[str, float] = {}

            def _fake_ocr(*args, **kwargs):
                time.sleep(0.08)
                timestamps["video_finished_at"] = time.perf_counter()
                meta = rvp.VideoMetadata(
                    input_file=str(clip),
                    output_file="",
                    width=160,
                    height=90,
                    fps=10.0,
                    duration_sec=0.3,
                    total_frames=3,
                    sampled_frames=3,
                )
                return [], {}, meta

            def _fake_audio(*args, **kwargs):
                timestamps["audio_started_at"] = time.perf_counter()
                return rvp.AudioRedactionReport(
                    model="gemma-4-E2B-it",
                    runtime="litert-lm (cpu/cpu)",
                    mode="mute",
                    chunks_checked=0,
                    total_audio_sec=0.3,
                    flagged_segments=[],
                )

            def _fake_render(*args, **kwargs):
                kwargs["output_video"].write_bytes(b"mp4")

            async def _run_gated(prompt: str):
                runner = InMemoryRunner(agent=root_agent, app_name="seq_gate_test")
                session = await runner.session_service.create_session(
                    app_name=runner.app_name, user_id="local"
                )
                texts: list[str] = []
                try:
                    async for ev in runner.run_async(
                        user_id="local",
                        session_id=session.id,
                        new_message=genai_types.Content(
                            role="user", parts=[genai_types.Part(text=prompt)]
                        ),
                    ):
                        if ev.content and ev.content.parts:
                            texts.append("".join(p.text or "" for p in ev.content.parts))
                    return texts
                finally:
                    await runner.session_service.delete_session(
                        app_name=runner.app_name, user_id="local", session_id=session.id
                    )

            with (
                patch.object(rvp, "build_analyzer", return_value=(None, [])),
                patch.object(rvp, "process_video_frames_parallel", side_effect=_fake_ocr),
                patch.object(rvp, "detect_audio_pii_with_gemma", side_effect=_fake_audio),
                patch.object(rvp, "render_redacted_video", side_effect=_fake_render),
                patch.object(rvp, "check_ffmpeg_available", return_value="ffmpeg"),
                patch.object(rvp, "_lookup_parallel_supported", return_value=False),
            ):
                texts = asyncio.run(
                    _run_gated(f'"{clip}" --workers 4 --no-gpu --redact-audio')
                )

            self.assertIn("video_finished_at", timestamps)
            self.assertIn("audio_started_at", timestamps)
            self.assertGreaterEqual(
                timestamps["audio_started_at"], timestamps["video_finished_at"]
            )
            self.assertTrue(
                any("sequentially after Video OCR" in t for t in texts),
                f"Expected sequential gating message in {texts}",
            )


if __name__ == "__main__":
    unittest.main()
