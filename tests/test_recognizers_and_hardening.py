from __future__ import annotations

import json
import os
import pathlib
import re
import sys
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import redact_video_pii as rvp  # noqa: E402


class TestCustomRecognizerBoundaries(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.analyzer, cls.entities = rvp.build_analyzer(
            custom_terms=["Alice"],
            redact_module_codes=True,
            include_person=False,
        )

    def _matches(self, text: str, entity_type: str, min_score: float = 0.4) -> list[str]:
        norm = rvp._normalize_ocr_text(text)
        res = self.analyzer.analyze(
            text=norm, language="en", entities=[entity_type], score_threshold=min_score
        )
        return [norm[r.start : r.end] for r in res]

    def test_student_id_underscore_and_cjk_boundaries(self) -> None:
        self.assertIn("212345678", self._matches("id_212345678", "VTC_STUDENT_ID"))
        self.assertIn("212345678", self._matches("學號212345678", "VTC_STUDENT_ID"))
        self.assertIn("XX123456X", self._matches("id_XX123456X", "VTC_STUDENT_ID"))
        self.assertIn("XX123456X", self._matches("學號XX123456X", "VTC_STUDENT_ID"))
        self.assertIn("2l2345678", self._matches("學號2l2345678", "VTC_STUDENT_ID"))
        self.assertIn("s2l2345678", self._matches("id_s2l2345678", "VTC_STUDENT_ID"))
        # Case sensitivity regressions
        self.assertEqual(self._matches("xx123456x", "VTC_STUDENT_ID"), [])
        self.assertEqual(self._matches("2L2345678", "VTC_STUDENT_ID"), [])
        self.assertEqual(self._matches("2i2345678", "VTC_STUDENT_ID"), [])
        self.assertEqual(self._matches("class2l2345678", "VTC_STUDENT_ID"), [])

    def test_email_underscore_and_cjk_boundaries(self) -> None:
        cjk_email = self._matches("電郵alex.chan@example.edu.hk", "EMAIL_ADDRESS")
        self.assertTrue(
            any("alex.chan@example.edu.hk" in m for m in cjk_email),
            f"Expected email covered in 電郵alex.chan@example.edu.hk, got {cjk_email}",
        )
        # Our custom OcrTolerantEmailRecognizer should match strictly without swallowing CJK
        ocr_email_rec = next(
            r for r in self.analyzer.registry.recognizers if r.name == "OcrTolerantEmailRecognizer"
        )
        custom_hits = ocr_email_rec.analyze("電郵alex.chan@example.edu.hk", ["EMAIL_ADDRESS"])
        self.assertEqual(
            ["電郵alex.chan@example.edu.hk"[h.start : h.end] for h in custom_hits],
            ["alex.chan@example.edu.hk"],
        )
        self.assertIn(
            "alex.chan@example.edu.hk",
            self._matches("alex.chan@example.edu.hk_backup", "EMAIL_ADDRESS"),
        )
        self.assertIn(
            "alex.chan@example.edu.hk",
            self._matches("alex.chan@example.edu.hk確認", "EMAIL_ADDRESS"),
        )
        user_email = self._matches("user_alex.chan@example.edu.hk", "EMAIL_ADDRESS")
        self.assertTrue(
            any("alex.chan@example.edu.hk" in m for m in user_email),
            f"Expected email match inside user_alex.chan@example.edu.hk, got {user_email}",
        )
        self.assertIn(
            "alex.chanOstu.example.edu.hk",
            self._matches("alex.chanOstu.example.edu.hk_1", "EMAIL_ADDRESS"),
        )
        self.assertIn(
            "alex.chanOstu.example.edu.hk",
            self._matches("電郵alex.chanOstu.example.edu.hk確認", "EMAIL_ADDRESS"),
        )
        self.assertIn(
            "alex@stu,example.edu.hk",
            self._matches("alex@stu,example.edu.hk", "EMAIL_ADDRESS"),
        )
        self.assertIn(
            "alex. chan@example.edu.hk",
            self._matches("alex. chan@example.edu.hk", "EMAIL_ADDRESS"),
        )
        # camelCase domain regressions
        self.assertEqual(self._matches("devOps.example.com", "EMAIL_ADDRESS"), [])
        self.assertEqual(self._matches("stackOverflow.com", "EMAIL_ADDRESS"), [])
        self.assertEqual(self._matches("bigQuery.google.com", "EMAIL_ADDRESS"), [])

    def test_phone_cjk_and_formats(self) -> None:
        self.assertTrue(
            any("9123 4567" in m for m in self._matches("電話：9123 4567", "PHONE_NUMBER"))
        )
        self.assertTrue(
            any("91234567" in m for m in self._matches("Tel: 91234567", "PHONE_NUMBER"))
        )
        self.assertIn("(852) 2345 6789", self._matches("(852) 2345 6789", "PHONE_NUMBER"))
        self.assertTrue(
            any("2345 6789" in m for m in self._matches("tel_852 2345 6789", "PHONE_NUMBER"))
        )
        self.assertEqual(self._matches("Build 20261223", "PHONE_NUMBER"), [])

    def test_hk_romanized_name_boundaries_and_regressions(self) -> None:
        self.assertIn("CHAN Tai Man", self._matches("姓名CHAN Tai Man", "HK_ROMANIZED_NAME"))
        self.assertIn("CHAN Tai Man", self._matches("user_CHAN Tai Man", "HK_ROMANIZED_NAME"))
        self.assertIn("AU Chun Kin", self._matches("學生AU Chun Kin", "HK_ROMANIZED_NAME"))
        self.assertIn("CHAN Tai", self._matches("CHAN Tai學號", "HK_ROMANIZED_NAME"))
        self.assertIn("CHAN Tai", self._matches("CHAN Tai_1", "HK_ROMANIZED_NAME"))
        self.assertIn("CHAN Tai", self._matches("CHAN Tai is present", "HK_ROMANIZED_NAME"))
        # False-positive regressions
        for text in (
            "Sun Microsystems is a company",
            "Law School has 100 students",
            "IP Address",
            "Local IP",
            "Public IP",
            "IPAddress",
            "IPConfig",
            "IPSec",
            "NGModule",
            "WANPort",
            "LOGin",
            "Hong  Kong Polytechnic",
            "Hong-Kong Polytechnic",
            "Hong Kong Polytechnic",
        ):
            with self.subTest(text=text):
                self.assertEqual(self._matches(text, "HK_ROMANIZED_NAME"), [])

    def test_url_module_and_custom_term_boundaries(self) -> None:
        self.assertIn("https://example.com/a", self._matches("網址https://example.com/a", "URL"))
        self.assertIn("192.168.1.10", self._matches("ip_192.168.1.10", "URL"))
        self.assertIn("localhost", self._matches("網址localhost", "URL"))
        self.assertIn("localhost", self._matches("Visit localhost.", "URL"))
        self.assertIn("192.168.1.10", self._matches("192.168.1.10.", "URL"))
        # Version-number regressions
        self.assertEqual(self._matches("1.22.0.1", "URL"), [])
        self.assertEqual(self._matches("v1.22.0.1", "URL"), [])

        # Module code & custom term next to _ and CJK
        self.assertIn("IT114105", self._matches("mod_IT114105", "VTC_MODULE_CODE"))
        self.assertIn("IT114105", self._matches("課程IT114105", "VTC_MODULE_CODE"))
        self.assertIn("SE3102-1A", self._matches("class_SE3102-1A", "VTC_MODULE_CODE"))
        self.assertIn("Alice", self._matches("user_Alice", "CUSTOM_TERM"))
        self.assertIn("alice", self._matches("姓名alice", "CUSTOM_TERM"))


class TestExplicitRegexFlags(unittest.TestCase):
    def test_all_custom_pattern_recognizers_set_explicit_flags(self) -> None:
        analyzer, _ = rvp.build_analyzer(
            custom_terms=["Alice"],
            redact_module_codes=True,
            include_person=False,
        )
        case_sensitive = re.DOTALL | re.MULTILINE
        case_insensitive = re.DOTALL | re.MULTILINE | re.IGNORECASE

        expected_by_entity = {
            "VTC_STUDENT_ID": case_sensitive,
            "HK_ROMANIZED_NAME": case_sensitive,
            "VTC_MODULE_CODE": case_insensitive,
            "CUSTOM_TERM": case_insensitive,
        }
        expected_by_name = {
            "OcrMisreadAtEmailRecognizer": case_sensitive,
            "OcrTolerantEmailRecognizer": case_insensitive,
            "LocalAndSchemeUrlRecognizer": case_insensitive,
            "HkPhoneRecognizer": case_insensitive,
        }

        found_entities: set[str] = set()
        found_names: set[str] = set()
        for rec in analyzer.registry.recognizers:
            if not isinstance(rec, rvp.PatternRecognizer):
                continue
            if rec.name in expected_by_name:
                found_names.add(rec.name)
                self.assertEqual(
                    rec.global_regex_flags,
                    expected_by_name[rec.name],
                    f"{rec.name} unexpected global_regex_flags",
                )
            for ent in rec.supported_entities:
                if ent in expected_by_entity:
                    found_entities.add(ent)
                    self.assertEqual(
                        rec.global_regex_flags,
                        expected_by_entity[ent],
                        f"{ent} ({rec.name}) unexpected global_regex_flags",
                    )

        self.assertEqual(found_entities, set(expected_by_entity))
        self.assertEqual(found_names, set(expected_by_name))


class TestRiskTieredBoxSlicing(unittest.TestCase):
    def test_whole_line_entities_constant(self) -> None:
        self.assertEqual(rvp._WHOLE_LINE_ENTITIES, frozenset({"VTC_STUDENT_ID"}))

    def test_student_id_keeps_full_token_while_names_and_urls_slice_tightly(self) -> None:
        line = "Student: 212345678  Name: CHAN Tai Man  https://example.edu.hk"
        tok = rvp.OcrToken(text=line, x=100, y=50, w=600, h=24, char_start=0, char_end=len(line))

        id_start = line.index("212345678")
        id_x1, id_x2 = rvp._slice_token_box(tok, id_start, id_start + 9, "VTC_STUDENT_ID")
        self.assertEqual((id_x1, id_x2), (tok.x, tok.x + tok.w))

        name_start = line.index("CHAN Tai Man")
        nm_x1, nm_x2 = rvp._slice_token_box(
            tok, name_start, name_start + len("CHAN Tai Man"), "HK_ROMANIZED_NAME"
        )
        self.assertGreater(nm_x1, tok.x)
        self.assertLess(nm_x2, tok.x + tok.w)

        url_start = line.index("https://example.edu.hk")
        u_x1, u_x2 = rvp._slice_token_box(
            tok, url_start, url_start + len("https://example.edu.hk"), "URL"
        )
        self.assertGreater(u_x1, tok.x)
        self.assertEqual(u_x2, tok.x + tok.w)

    def test_analyze_ocr_lines_applies_whole_line_for_student_id(self) -> None:
        analyzer, entities = rvp.build_analyzer([], include_person=False)
        line = "ID: 212345678  Portal Demo Header"
        tok = rvp.OcrToken(text=line, x=50, y=40, w=500, h=24, char_start=0, char_end=len(line))
        dets = rvp._analyze_ocr_lines(
            ocr_lines=[(line, [tok])],
            width=1920,
            height=1080,
            analyzer=analyzer,
            entities=entities,
            padding_px=0,
            min_score=0.4,
        )
        id_dets = [d for d in dets if d.entity_type == "VTC_STUDENT_ID"]
        self.assertEqual(len(id_dets), 1)
        self.assertEqual((id_dets[0].x, id_dets[0].w), (50, 500))


class TestBoundedStaticRefresh(unittest.TestCase):
    def _write_identical_clip(self, path: pathlib.Path, n_frames: int = 6) -> None:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        vw = cv2.VideoWriter(str(path), fourcc, 10.0, (320, 180))
        frame = np.full((180, 320, 3), 240, dtype=np.uint8)
        for _ in range(n_frames):
            vw.write(frame)
        vw.release()

    def test_refresh_triggers_after_n_consecutive_static_frames(self) -> None:
        analyzer, entities = rvp.build_analyzer([], include_person=False)
        with tempfile.TemporaryDirectory() as td:
            clip = pathlib.Path(td) / "static.mp4"
            ckpt = pathlib.Path(td) / "ckpt.jsonl"
            self._write_identical_clip(clip, n_frames=6)

            with patch.object(rvp, "extract_ocr_lines", return_value=[]) as mock_ocr:
                rvp.process_video_frames_parallel(
                    video_path=clip,
                    analyzer=analyzer,
                    entities=entities,
                    ocr_lang="ch+en",
                    padding_px=4,
                    min_score=0.4,
                    sample_fps=2.0,
                    scene_threshold=12.0,
                    no_sample=True,
                    workers=1,
                    preview_frames=False,
                    preview_dir=pathlib.Path(td) / "prev",
                    checkpoint_path=ckpt,
                    resume=False,
                    static_refresh_frames=2,
                )
                # Frame 0 OCR, 1-2 static (consecutive=2), frame 3 forced OCR, 4-5 static
                self.assertEqual(mock_ocr.call_count, 2)

            header = json.loads(ckpt.read_text(encoding="utf-8").splitlines()[0])["header"]
            self.assertEqual(header["static_refresh_frames"], 2)

    def test_zero_disables_static_refresh(self) -> None:
        analyzer, entities = rvp.build_analyzer([], include_person=False)
        with tempfile.TemporaryDirectory() as td:
            clip = pathlib.Path(td) / "static.mp4"
            self._write_identical_clip(clip, n_frames=6)

            with patch.object(rvp, "extract_ocr_lines", return_value=[]) as mock_ocr:
                rvp.process_video_frames_parallel(
                    video_path=clip,
                    analyzer=analyzer,
                    entities=entities,
                    ocr_lang="ch+en",
                    padding_px=4,
                    min_score=0.4,
                    sample_fps=2.0,
                    scene_threshold=12.0,
                    no_sample=True,
                    workers=1,
                    preview_frames=False,
                    preview_dir=pathlib.Path(td) / "prev",
                    checkpoint_path=None,
                    resume=False,
                    static_refresh_frames=0,
                )
                self.assertEqual(mock_ocr.call_count, 1)


class TestFlickerAndPrivacyScrubber(unittest.TestCase):
    def test_drop_isolated_flicker_long_prefix_and_opposite_corners(self) -> None:
        seg_long = rvp.RedactionSegment(
            x=100, y=100, w=200, h=30, t_start=0.0, t_end=10.0, entity_types=["EMAIL_ADDRESS"]
        )
        seg_after_long = rvp.RedactionSegment(
            x=105, y=105, w=200, h=30, t_start=10.02, t_end=10.036, entity_types=["EMAIL_ADDRESS"]
        )
        kept = rvp._drop_isolated_flicker(
            [seg_long, seg_after_long], min_duration_sec=0.04, max_time_gap_sec=0.10
        )
        self.assertEqual(len(kept), 2)

        h1 = rvp.RedactionSegment(
            x=10, y=10, w=120, h=24, t_start=5.0, t_end=5.016, entity_types=["PERSON"]
        )
        h2 = rvp.RedactionSegment(
            x=1700, y=950, w=120, h=24, t_start=5.0, t_end=5.016, entity_types=["PERSON"]
        )
        self.assertEqual(
            rvp._drop_isolated_flicker([h1, h2], min_duration_sec=0.04, max_time_gap_sec=0.10),
            [],
        )

    def test_privacy_scrub_span_processor_and_exporter(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            jsonl_path = pathlib.Path(td) / "trace.jsonl"
            with rvp._trace_session(True, jsonl_path=jsonl_path, perfetto_path=None) as (
                tracer,
                active_jsonl,
                _,
            ):
                self.assertEqual(active_jsonl, jsonl_path)
                with tracer.start_as_current_span("scrub.check") as span:
                    span.set_attribute("prompt", "CHAN Tai Man")
                    span.set_attribute("gen_ai.prompt.0.content", "alex.chan@example.edu.hk")
                    span.set_attribute("gcp.vertex.agent.llm_request", "raw ocr")
                    span.set_attribute("ocr_text", "secret text")
                    span.set_attribute("error.message", "boom")
                    span.set_attribute("local_path", r"C:\Users\alice\Videos\demo.mp4")
                    span.set_attribute("frame_idx", 7)

            raw = jsonl_path.read_text(encoding="utf-8")
            for leaked in ("CHAN Tai Man", "alex.chan@example.edu.hk", "raw ocr", "secret text", "boom"):
                self.assertNotIn(leaked, raw)
            self.assertNotIn(r"C:\Users", raw)
            rec = json.loads(raw.strip())
            self.assertEqual(rec["attributes"]["local_path"], "demo.mp4")
            self.assertEqual(rec["attributes"]["frame_idx"], 7)


class TestRapidOcrV3AndModelSelection(unittest.TestCase):
    def test_resolve_ocr_model(self) -> None:
        self.assertEqual(rvp._resolve_ocr_model(rvp.OcrModel.AUTO, use_cuda=True), "server")
        self.assertEqual(rvp._resolve_ocr_model(rvp.OcrModel.AUTO, use_cuda=False), "mobile")
        self.assertEqual(rvp._resolve_ocr_model(rvp.OcrModel.MOBILE, use_cuda=True), "mobile")
        self.assertEqual(rvp._resolve_ocr_model(rvp.OcrModel.SERVER, use_cuda=False), "server")
        self.assertEqual(rvp._resolve_ocr_model("auto", use_cuda=True), "server")
        self.assertEqual(rvp._resolve_ocr_model("mobile", use_cuda=True), "mobile")

    def test_build_rapidocr_v3_disables_cls_for_desktop_recordings(self) -> None:
        captured: dict[str, object] = {}

        def fake_rapid_ocr(params=None):
            captured["params"] = params
            return object()

        with patch("rapidocr.RapidOCR", side_effect=fake_rapid_ocr):
            rvp._build_rapidocr_v3(use_cuda=True, resolved_model="server")

        self.assertIn("params", captured)
        params = captured["params"]
        self.assertIs(params["Global.use_cls"], False)
        self.assertIs(params["EngineConfig.onnxruntime.use_cuda"], True)
        self.assertEqual(params["Det.model_type"].name, "SERVER")
        self.assertEqual(params["Rec.model_type"].name, "SERVER")

    def test_extract_ocr_lines_rapidocr_v3_and_legacy_outputs(self) -> None:
        from types import SimpleNamespace

        frame = np.full((120, 400, 3), 255, dtype=np.uint8)
        box1 = [[10, 10], [180, 10], [180, 36], [10, 36]]
        box2 = [[190, 10], [360, 10], [360, 36], [190, 36]]
        v3_out = SimpleNamespace(
            boxes=np.array([box1, box2]),
            txts=("ID: 212345678", "陳大文"),
            scores=np.array([0.99, 0.96]),
        )
        legacy_out = ([(box1, "ID: 212345678", 0.99), (box2, "陳大文", 0.96)], [0.1, 0.0, 0.2])

        with patch.object(rvp, "_get_rapidocr", return_value=lambda _img: v3_out):
            lines_v3 = rvp.extract_ocr_lines_rapidocr(frame, ocr_scale=1.0, use_cuda=True)
        self.assertEqual(len(lines_v3), 1)
        self.assertEqual(lines_v3[0][0], "ID: 212345678 陳大文")
        self.assertEqual(len(lines_v3[0][1]), 2)

        with patch.object(rvp, "_get_rapidocr", return_value=lambda _img: legacy_out):
            lines_legacy = rvp.extract_ocr_lines_rapidocr(frame, ocr_scale=1.0, use_cuda=False)
        self.assertEqual(len(lines_legacy), 1)
        self.assertEqual(lines_legacy[0][0], "ID: 212345678 陳大文")

        # Empty outputs return []
        empty_v3 = SimpleNamespace(boxes=None, txts=None, scores=None)
        self.assertEqual(rvp._parse_rapidocr_output(empty_v3), [])
        self.assertEqual(rvp._parse_rapidocr_output((None, None)), [])

    def test_checkpoint_includes_ocr_model_and_cli_help(self) -> None:
        from typer.testing import CliRunner

        runner = CliRunner()
        res = runner.invoke(rvp.app, ["--help"])
        self.assertEqual(res.exit_code, 0)
        self.assertIn("--ocr-model", res.output)

        analyzer, entities = rvp.build_analyzer([], include_person=False)
        with tempfile.TemporaryDirectory() as td:
            clip = pathlib.Path(td) / "clip.mp4"
            ckpt = pathlib.Path(td) / "ckpt.jsonl"
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            vw = cv2.VideoWriter(str(clip), fourcc, 10.0, (256, 128))
            vw.write(np.full((128, 256, 3), 240, dtype=np.uint8))
            vw.release()
            with patch.object(rvp, "extract_ocr_lines", return_value=[]):
                rvp.process_video_frames_parallel(
                    video_path=clip,
                    analyzer=analyzer,
                    entities=entities,
                    ocr_lang="ch+en",
                    padding_px=4,
                    min_score=0.4,
                    sample_fps=2.0,
                    scene_threshold=12.0,
                    no_sample=True,
                    workers=1,
                    preview_frames=False,
                    preview_dir=pathlib.Path(td) / "prev",
                    checkpoint_path=ckpt,
                    resume=False,
                    use_cuda=True,
                    ocr_model=rvp.OcrModel.AUTO,
                )
            header = json.loads(ckpt.read_text(encoding="utf-8").splitlines()[0])["header"]
            self.assertEqual(header["ocr_model"], "server")


class TestLocalVlmVerifyAndBenchmark(unittest.TestCase):
    def _write_scene_clip(self, path: pathlib.Path) -> None:
        # 10 frames @ 10 fps (1.0s): 4 bright, 3 dark (scene change at 4), 3 bright (scene change at 7)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        vw = cv2.VideoWriter(str(path), fourcc, 10.0, (320, 180))
        bright = np.full((180, 320, 3), 240, dtype=np.uint8)
        dark = np.full((180, 320, 3), 30, dtype=np.uint8)
        for frm in [bright] * 4 + [dark] * 3 + [bright] * 3:
            vw.write(frm)
        vw.release()

    def test_select_vlm_frame_indices_all_four_modes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            clip = pathlib.Path(td) / "scenes.mp4"
            self._write_scene_clip(clip)

            all_sel, total, fps = rvp._select_vlm_frame_indices(clip, rvp.VlmVerifyMode.ALL)
            self.assertEqual(total, 10)
            self.assertAlmostEqual(fps, 10.0, delta=0.1)
            self.assertEqual(len(all_sel), 10)

            ns_sel, _, _ = rvp._select_vlm_frame_indices(clip, rvp.VlmVerifyMode.NON_STATIC)
            self.assertEqual([i for i, _ in ns_sel], [0, 4, 7])

            kf_sel, _, _ = rvp._select_vlm_frame_indices(
                clip, rvp.VlmVerifyMode.KEYFRAMES, scene_threshold=12.0, scene_cooldown_sec=0.1
            )
            self.assertEqual([i for i, _ in kf_sel], [0, 4, 7])

            samp_sel, _, _ = rvp._select_vlm_frame_indices(
                clip, rvp.VlmVerifyMode.SAMPLE, sample_fps=2.0
            )
            self.assertEqual([i for i, _ in samp_sel], [0, 5])

    def test_verify_video_with_local_vlm_reuse_reset_flagging_and_cleanup(self) -> None:
        from types import SimpleNamespace

        conv_created = 0
        conv_closed = 0
        engine_closed = False
        send_calls = 0

        class FakeConv:
            def send_message(self, msg, response_format=None):
                nonlocal send_calls
                send_calls += 1
                if send_calls == 3:
                    return {
                        "content": [
                            {
                                "text": json.dumps(
                                    {
                                        "has_pii": True,
                                        "categories": ["email_address", "PERSON_NAME", "organization_name"],
                                    }
                                )
                            }
                        ]
                    }
                return {"content": [{"text": json.dumps({"has_pii": False, "categories": []})}]}

            def close(self):
                nonlocal conv_closed
                conv_closed += 1

        class FakeEngine:
            def create_conversation(self, **kwargs):
                nonlocal conv_created
                conv_created += 1
                return FakeConv()

            def close(self):
                nonlocal engine_closed
                engine_closed = True

        fake_lm = SimpleNamespace(
            ResponseFormat=SimpleNamespace(json=lambda schema: schema),
            SamplerConfig=lambda **kwargs: kwargs,
            ConstrainedDecodingConfig=lambda **kwargs: kwargs,
            LiteRtLmConstraintProviderType=SimpleNamespace(LL_GUIDANCE="LL_GUIDANCE"),
            ThinkingConfig=lambda **kwargs: kwargs,
            Contents=lambda items: items,
            Content=SimpleNamespace(ImageBytes=lambda b: b, Text=lambda t: t),
        )

        with tempfile.TemporaryDirectory() as td:
            clip = pathlib.Path(td) / "vlm.mp4"
            self._write_scene_clip(clip)
            # 5 frames sampled @ 5 fps with conv_reset_frames=2 -> 3 conversations created & closed
            rep = rvp.verify_video_with_local_vlm(
                video_path=clip,
                mode=rvp.VlmVerifyMode.SAMPLE,
                sample_fps=5.0,
                conv_reset_frames=2,
                engine_factory=lambda: (FakeEngine(), "litert-lm (gpu/gpu)", fake_lm),
            )

        self.assertEqual(rep.frames_checked, 5)
        self.assertEqual(conv_created, 3)
        self.assertEqual(conv_closed, 3)
        self.assertTrue(engine_closed)
        self.assertFalse(rep.passed)
        self.assertEqual(len(rep.flagged_frames), 1)
        self.assertEqual(rep.flagged_frames[0].frame_idx, 4)
        self.assertEqual(rep.flagged_frames[0].categories, ["email_address", "person_name"])

        audit = rvp.AuditReport(
            generated_at_utc="2026-12-24T00:00:00+00:00",
            mode=rvp.RedactionMode.BOX,
            encoder="libx264",
            ocr_languages="ch+en",
            padding_px=6,
            sample_fps=2.0,
            scene_threshold=12.0,
            video=rvp.VideoMetadata(
                input_file="in.mp4",
                output_file="out.mp4",
                width=320,
                height=180,
                fps=10.0,
                duration_sec=1.0,
                total_frames=10,
                sampled_frames=10,
            ),
            entity_summary={},
            total_redaction_segments=0,
            segments=[],
            vlm_verification=rep,
        )
        dumped = json.loads(audit.model_dump_json())
        self.assertFalse(dumped["vlm_verification"]["passed"])
        self.assertEqual(dumped["vlm_verification"]["runtime"], "litert-lm (gpu/gpu)")

    def test_verify_video_with_local_vlm_closes_engine_on_exception(self) -> None:
        from types import SimpleNamespace

        engine_closed = False

        class BoomConv:
            def send_message(self, msg, response_format=None):
                raise RuntimeError("boom")

            def close(self):
                pass

        class BoomEngine:
            def create_conversation(self, **kwargs):
                return BoomConv()

            def close(self):
                nonlocal engine_closed
                engine_closed = True

        fake_lm = SimpleNamespace(
            ResponseFormat=SimpleNamespace(json=lambda schema: schema),
            SamplerConfig=lambda **kwargs: kwargs,
            Contents=lambda items: items,
            Content=SimpleNamespace(ImageBytes=lambda b: b, Text=lambda t: t),
        )

        with tempfile.TemporaryDirectory() as td:
            clip = pathlib.Path(td) / "boom.mp4"
            self._write_scene_clip(clip)
            with self.assertRaises(RuntimeError):
                rvp.verify_video_with_local_vlm(
                    video_path=clip,
                    mode=rvp.VlmVerifyMode.KEYFRAMES,
                    engine_factory=lambda: (BoomEngine(), "litert-lm (gpu/gpu)", fake_lm),
                )
        self.assertTrue(engine_closed)

    def test_benchmark_eta_and_cli_leaves_no_outputs(self) -> None:
        from typer.testing import CliRunner

        self.assertEqual(rvp._estimate_eta_str(100, 0.5), "50s")
        self.assertEqual(rvp._estimate_eta_str(0, 1.0), "0s")
        self.assertEqual(rvp._estimate_eta_str(3600, 1.0), "1h 00m 00s")

        runner = CliRunner()
        help_res = runner.invoke(rvp.app, ["--help"], env={"COLUMNS": "160"})
        self.assertEqual(help_res.exit_code, 0)
        for flag in (
            "--vlm-verify",
            "--vlm-verify-only",
            "--vlm-verify-mode",
            "--vlm-verify-fps",
            "--benchmark",
            "--benchmark-models",
            "--refresh-benchmark",
            "--scan-static",
        ):
            self.assertIn(flag, help_res.output)

        with tempfile.TemporaryDirectory() as td:
            clip = pathlib.Path(td) / "bench.mp4"
            self._write_scene_clip(clip)
            total, fps, dur, w, h, picks, frames = rvp._instant_seek_sample_frames(clip)
            self.assertEqual(total, 10)
            self.assertEqual((w, h), (320, 180))
            self.assertEqual(len(picks), 3)
            self.assertEqual(picks, [1, 5, 8])
            self.assertEqual(len(frames), 3)
            # Confirm instant seek calls cap.set(CAP_PROP_POS_FRAMES, ...) exactly 3 times
            # and reads ONLY 3 frames (never scans all 10 frames!).
            real_vc = cv2.VideoCapture
            reads = 0
            seeks = 0

            class CountingCap:
                def __init__(self, path):
                    self._cap = real_vc(path)

                def isOpened(self):
                    return self._cap.isOpened()

                def get(self, prop):
                    return self._cap.get(prop)

                def set(self, prop, val):
                    nonlocal seeks
                    if prop == cv2.CAP_PROP_POS_FRAMES:
                        seeks += 1
                    return self._cap.set(prop, val)

                def read(self):
                    nonlocal reads
                    reads += 1
                    return self._cap.read()

                def release(self):
                    return self._cap.release()

            with patch.object(rvp.cv2, "VideoCapture", side_effect=CountingCap):
                rvp._instant_seek_sample_frames(clip)
            self.assertEqual(seeks, 3)
            self.assertEqual(reads, 3)

            with patch.object(rvp, "run_hardware_benchmark") as mock_bench:
                res = runner.invoke(
                    rvp.app,
                    [str(clip), "--benchmark", "--benchmark-models", "v5-mobile,vlm"],
                )
            self.assertEqual(res.exit_code, 0, res.output)
            mock_bench.assert_called_once()
            self.assertFalse((pathlib.Path(td) / "bench_redacted.mp4").exists())
            self.assertFalse((pathlib.Path(td) / "bench_redaction_report.json").exists())

    def test_vlm_verify_only_skips_ocr_ffmpeg_and_updates_report(self) -> None:
        from typer.testing import CliRunner

        runner = CliRunner()
        fake_vlm_report = rvp.VlmVerificationReport(
            model="gemma-4-E2B-it",
            runtime="litert-lm (gpu/gpu)",
            mode="keyframes",
            frames_checked=3,
            total_frames=10,
            passed=True,
            flagged_frames=[],
        )
        with tempfile.TemporaryDirectory() as td:
            td_path = pathlib.Path(td)
            # Case 1: *_redacted.mp4 with existing *_redaction_report.json updates in place
            redacted = td_path / "demo_redacted.mp4"
            self._write_scene_clip(redacted)
            report_path = td_path / "demo_redaction_report.json"
            base_report = rvp.AuditReport(
                generated_at_utc="2026-12-24T00:00:00+00:00",
                mode=rvp.RedactionMode.BOX,
                encoder="libx264",
                ocr_languages="ch+en",
                padding_px=6,
                sample_fps=2.0,
                scene_threshold=12.0,
                video=rvp.VideoMetadata(
                    input_file="demo.mp4",
                    output_file="demo_redacted.mp4",
                    width=320,
                    height=180,
                    fps=10.0,
                    duration_sec=1.0,
                    total_frames=10,
                    sampled_frames=3,
                ),
                entity_summary={},
                total_redaction_segments=0,
                segments=[],
            )
            report_path.write_text(base_report.model_dump_json(indent=2), encoding="utf-8")

            with (
                patch.object(rvp, "verify_video_with_local_vlm", return_value=fake_vlm_report) as mock_vlm,
                patch.object(rvp, "process_video_frames_parallel") as mock_ocr,
                patch.object(rvp, "render_redacted_video") as mock_ffmpeg,
            ):
                res = runner.invoke(
                    rvp.app,
                    [str(redacted), "--vlm-verify-only", "--vlm-verify-mode", "keyframes"],
                )
            self.assertEqual(res.exit_code, 0, res.output)
            mock_vlm.assert_called_once()
            mock_ocr.assert_not_called()
            mock_ffmpeg.assert_not_called()
            updated = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertTrue(updated["vlm_verification"]["passed"])
            self.assertEqual(updated["vlm_verification"]["frames_checked"], 3)

            # Case 2: standalone video without matching report writes *_vlm_verification.json
            standalone = td_path / "standalone.mp4"
            self._write_scene_clip(standalone)
            with (
                patch.object(rvp, "verify_video_with_local_vlm", return_value=fake_vlm_report),
                patch.object(rvp, "process_video_frames_parallel") as mock_ocr2,
                patch.object(rvp, "render_redacted_video") as mock_ffmpeg2,
            ):
                res2 = runner.invoke(rvp.app, [str(standalone), "--vlm-verify-only"])
            self.assertEqual(res2.exit_code, 0, res2.output)
            mock_ocr2.assert_not_called()
            mock_ffmpeg2.assert_not_called()
            sidecar = td_path / "standalone_vlm_verification.json"
            self.assertTrue(sidecar.is_file())
            self.assertTrue(json.loads(sidecar.read_text(encoding="utf-8"))["passed"])

    def test_benchmark_llm_guard_uses_3_frame_seek_and_closes_guard(self) -> None:
        from typer.testing import CliRunner

        runner = CliRunner()
        batch_calls: list[int] = []
        guard_closed = False

        class FakeGuard:
            def __init__(self, model=None, try_gpu=False):
                self.model = "gemma-4-E2B-it"
                self.backend = "gpu"

            def _check_batch(self, batch):
                batch_calls.append(len(batch))

            def close(self):
                nonlocal guard_closed
                guard_closed = True

        with tempfile.TemporaryDirectory() as td:
            clip = pathlib.Path(td) / "guard_bench.mp4"
            cache_file = pathlib.Path(td) / "hw_cache.json"
            self._write_scene_clip(clip)
            with (
                patch.dict(os.environ, {"VIDEO_PII_BENCHMARK_CACHE": str(cache_file)}),
                patch.object(rvp, "LlmPiiGuard", FakeGuard),
                patch.object(rvp, "_build_rapidocr_v3", return_value=lambda _img: None),
                patch.object(rvp, "_parse_rapidocr_output", return_value=[]),
            ):
                res = runner.invoke(
                    rvp.app,
                    [str(clip), "--benchmark", "--benchmark-models", "llm-guard"],
                    env={"COLUMNS": "160"},
                )
            self.assertEqual(res.exit_code, 0, res.output)
            self.assertEqual(batch_calls, [16, 16, 16])
            self.assertTrue(guard_closed)
            self.assertIn("Local Gemma 4 Text Guard Benchmark", res.output)
            self.assertFalse((pathlib.Path(td) / "guard_bench_redacted.mp4").exists())
            self.assertFalse((pathlib.Path(td) / "guard_bench_redaction_report.json").exists())

    def test_benchmark_cache_hit_and_refresh(self) -> None:
        from types import SimpleNamespace
        from typer.testing import CliRunner

        self.assertEqual(
            list(rvp.DEFAULT_BENCHMARK_MODELS),
            ["v5-mobile", "v5-server", "tesseract", "llm-guard", "audio"],
        )

        runner = CliRunner()
        counts = {"ocr": 0, "guard": 0, "audio": 0, "seek": 0}
        real_seek = rvp._instant_seek_sample_frames

        def _counting_seek(path):
            counts["seek"] += 1
            return real_seek(path)

        class FakeGuard:
            def __init__(self, model=None, try_gpu=False):
                counts["guard"] += 1
                self.model = "gemma-4-E2B-it"
                self.backend = "gpu"

            def _check_batch(self, batch):
                pass

            def close(self):
                pass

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
            ConstrainedDecodingConfig=lambda **kw: kw,
            LiteRtLmConstraintProviderType=SimpleNamespace(LL_GUIDANCE="LL_GUIDANCE"),
            ThinkingConfig=lambda **kw: kw,
            Contents=lambda items: items,
            Content=SimpleNamespace(AudioBytes=lambda b: b, Text=lambda t: t),
        )

        def _fake_ocr_engine(use_cuda=False, resolved_model="mobile"):
            def _run(_img):
                counts["ocr"] += 1
                return None

            return _run

        with tempfile.TemporaryDirectory() as td:
            clip = pathlib.Path(td) / "secret_student_recording.mp4"
            cache_file = pathlib.Path(td) / "hardware_benchmark.json"
            self._write_scene_clip(clip)

            with (
                patch.dict(os.environ, {"VIDEO_PII_BENCHMARK_CACHE": str(cache_file)}),
                patch.object(rvp, "_instant_seek_sample_frames", side_effect=_counting_seek),
                patch.object(rvp, "probe_rapidocr_cuda", return_value=False),
                patch.object(rvp, "_has_rapidocr_v3", return_value=True),
                patch.object(rvp, "_build_rapidocr_v3", side_effect=_fake_ocr_engine),
                patch.object(rvp, "_parse_rapidocr_output", return_value=[]),
                patch.object(rvp.shutil, "which", return_value=None),
                patch.object(rvp, "check_ffmpeg_available", return_value="ffmpeg"),
                patch.object(rvp, "LlmPiiGuard", FakeGuard),
                patch.object(
                    rvp,
                    "_build_litert_audio_engine",
                    side_effect=lambda *a, **kw: (
                        counts.__setitem__("audio", counts["audio"] + 1)
                        or (FakeAudioEngine(), "litert-lm (gpu/gpu)", fake_lm)
                    ),
                ),
                patch.object(
                    rvp,
                    "_extract_audio_chunk_wav_bytes",
                    return_value=rvp._pcm16_to_wav_bytes(np.zeros(48000, dtype=np.int16)),
                ),
            ):
                # Run 1: cache miss -> measures OCR + llm-guard + audio and writes cache
                res1 = runner.invoke(
                    rvp.app,
                    [str(clip), "--benchmark", "--benchmark-models", "v5-mobile,llm-guard,audio"],
                    env={"COLUMNS": "160"},
                )
                self.assertEqual(res1.exit_code, 0, res1.output)
                self.assertTrue(cache_file.is_file())
                raw_cache = cache_file.read_text(encoding="utf-8")
                self.assertNotIn("secret_student_recording", raw_cache)
                self.assertNotIn(str(clip), raw_cache)
                self.assertEqual(counts["seek"], 1)
                self.assertGreater(counts["ocr"], 0)
                self.assertEqual(counts["guard"], 1)
                self.assertEqual(counts["audio"], 1)

                # Confirm resolution-independent keys for llm-guard & audio, bucketed for OCR
                cache_json = json.loads(raw_cache)
                keys = list(cache_json["entries"].keys())
                self.assertTrue(any("res=320x180" in k for k in keys))
                self.assertTrue(any("res=any" in k for k in keys))

                # Run 2: cache hit -> zero frame seek, zero OCR/guard/audio calls
                counts_before = dict(counts)
                res2 = runner.invoke(
                    rvp.app,
                    [str(clip), "--benchmark", "--benchmark-models", "v5-mobile,llm-guard,audio"],
                    env={"COLUMNS": "160"},
                )
                self.assertEqual(res2.exit_code, 0, res2.output)
                self.assertIn("loaded from local cache", res2.output)
                self.assertIn("OCR Model Benchmark", res2.output)
                self.assertIn("Opt. Workers", res2.output)
                self.assertIn("Eff. ms/frame", res2.output)
                self.assertIn("optimal_workers", raw_cache)
                self.assertIsInstance(
                    rvp._lookup_optimal_ocr_workers(
                        rvp.OcrEngine.RAPIDOCR,
                        rvp.OcrModel.MOBILE,
                        use_gpu=True,
                        width=320,
                        height=180,
                    ),
                    int,
                )
                self.assertIn("Local Gemma 4 Text Guard Benchmark", res2.output)
                self.assertIn("Local Gemma 4 Audio PII Benchmark", res2.output)
                self.assertNotIn("~15%", res2.output)
                self.assertIn("Optional 1-pass exact static-frame scan (--scan-static,", res2.output)
                self.assertEqual(counts, counts_before)

                # Run 3: --refresh-benchmark forces full re-measurement
                res3 = runner.invoke(
                    rvp.app,
                    [
                        str(clip),
                        "--benchmark",
                        "--benchmark-models",
                        "v5-mobile,llm-guard,audio",
                        "--refresh-benchmark",
                    ],
                    env={"COLUMNS": "160"},
                )
                self.assertEqual(res3.exit_code, 0, res3.output)
                self.assertEqual(counts["seek"], counts_before["seek"] + 1)
                self.assertGreater(counts["ocr"], counts_before["ocr"])
                self.assertEqual(counts["guard"], counts_before["guard"] + 1)
                self.assertEqual(counts["audio"], counts_before["audio"] + 1)

    def test_benchmark_scan_static_computes_exact_counts(self) -> None:
        from typer.testing import CliRunner

        runner = CliRunner()
        with tempfile.TemporaryDirectory() as td:
            clip = pathlib.Path(td) / "scan_demo.mp4"
            cache_file = pathlib.Path(td) / "hw_cache.json"
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            vw = cv2.VideoWriter(str(clip), fourcc, 10.0, (640, 360))
            base = np.full((360, 640, 3), 240, dtype=np.uint8)
            # Frame 0: base (full-frame OCR + keyframe)
            vw.write(base)
            # Frames 1..4: identical static frames
            for _ in range(4):
                vw.write(base)
            # Frame 5: small high-contrast ROI patch (Dirty-ROI)
            roi_f1 = base.copy()
            cv2.rectangle(roi_f1, (40, 40), (96, 84), (10, 10, 200), -1)
            vw.write(roi_f1)
            # Frame 6: small shifted ROI patch (Dirty-ROI)
            roi_f2 = base.copy()
            cv2.rectangle(roi_f2, (48, 40), (104, 84), (10, 10, 200), -1)
            vw.write(roi_f2)
            # Frame 7: full scene change
            dark = np.full((360, 640, 3), 25, dtype=np.uint8)
            vw.write(dark)
            # Frame 8: full scene change back to light
            vw.write(base)
            vw.release()

            profile = rvp._scan_video_static_profile(
                clip, scene_threshold=12.0, static_refresh_frames=120
            )
            self.assertEqual(profile["total_frames"], 9)
            self.assertEqual(
                profile["static_frames"] + profile["roi_frames"] + profile["full_ocr_frames"],
                9,
            )
            self.assertGreaterEqual(profile["full_ocr_frames"], 3)
            self.assertGreaterEqual(profile["roi_frames"], 1)
            self.assertGreaterEqual(profile["static_frames"], 1)
            self.assertGreaterEqual(profile["keyframes"], 2)
            self.assertGreaterEqual(profile["non_static_vlm_frames"], 2)

            with (
                patch.dict(os.environ, {"VIDEO_PII_BENCHMARK_CACHE": str(cache_file)}),
                patch.object(rvp, "probe_rapidocr_cuda", return_value=False),
                patch.object(rvp, "_has_rapidocr_v3", return_value=True),
                patch.object(rvp, "_build_rapidocr_v3", return_value=lambda _img: None),
                patch.object(rvp, "_parse_rapidocr_output", return_value=[]),
            ):
                res = runner.invoke(
                    rvp.app,
                    [
                        str(clip),
                        "--benchmark",
                        "--scan-static",
                        "--benchmark-models",
                        "v5-mobile",
                    ],
                    env={"COLUMNS": "160"},
                )
            self.assertEqual(res.exit_code, 0, res.output)
            self.assertIn("Exact Static-Frame Profile", res.output)
            self.assertIn("Tile mode (exact)", res.output)
            self.assertNotIn("~15%", res.output)
            self.assertFalse((pathlib.Path(td) / "scan_demo_redacted.mp4").exists())
            self.assertFalse((pathlib.Path(td) / "scan_demo_redaction_report.json").exists())

    def test_simd_dirty_tiles_and_nvdec_fallback_cleanup(self) -> None:
        # 1. Divisible (960x540) and non-divisible (643x361) dimensions produce consistent hits
        for h, w in ((540, 960), (361, 643)):
            base = np.full((h, w, 3), 240, dtype=np.uint8)
            mod = base.copy()
            # Small colored patch (tests BGR max-channel cv2.max path)
            cv2.rectangle(mod, (30, 30), (48, 44), (240, 210, 180), -1)
            cnt_same, roi_same = rvp._detect_dirty_tiles(base, base, w * 2, h * 2)
            self.assertEqual((cnt_same, roi_same), (0, None))
            cnt_mod, roi_mod = rvp._detect_dirty_tiles(base, mod, w * 2, h * 2)
            self.assertGreaterEqual(cnt_mod, 1)
            self.assertIsNotNone(roi_mod)
            # Reference numpy check matches SIMD cv2.max + threshold exactly
            diff_ref = np.max(cv2.absdiff(base, mod), axis=2) >= rvp.TILE_PIXEL_DIFF_THRESHOLD
            self.assertGreaterEqual(int(diff_ref.sum()), rvp.TILE_MIN_CHANGED_PIXELS)

        # 2. _iter_tile_frames cleanly falls back to CPU when FFmpeg CUDA pipe returns empty
        closed_stdout = False
        terminated = False

        class FakeStdout:
            def read(self, _n: int) -> bytes:
                return b""

            def close(self) -> None:
                nonlocal closed_stdout
                closed_stdout = True

        class FakeProc:
            def __init__(self, *args, **kwargs) -> None:
                self.stdout = FakeStdout()
                self.stderr = None

            def poll(self):
                return None

            def terminate(self) -> None:
                nonlocal terminated
                terminated = True

            def wait(self, timeout=None):
                return 0

        with tempfile.TemporaryDirectory() as td:
            clip = pathlib.Path(td) / "fallback.mp4"
            self._write_scene_clip(clip)
            with (
                patch.object(rvp.shutil, "which", return_value="fake_bin"),
                patch.object(rvp.subprocess, "Popen", FakeProc),
            ):
                with rvp._iter_tile_frames(clip, 320, 180, use_gpu=True) as (backend, frames):
                    collected = list(frames)
            self.assertEqual(backend, "CPU")
            self.assertEqual(len(collected), 10)
            self.assertTrue(closed_stdout)
            self.assertTrue(terminated)

    def test_benchmark_ocr_worker_sweep_finds_optimum_and_stops_early(self) -> None:
        import threading
        import time as _time

        frames = [np.zeros((90, 160, 3), dtype=np.uint8) for _ in range(3)]

        # 1. Scales cleanly 1w -> 2w (~50% lower eff ms), saturates at 2 slots (< 8% gain at 4w -> stops before 6w)
        sem = threading.Semaphore(2)
        created = 0

        def _factory_plateau():
            nonlocal created
            created += 1

            def _run(_img):
                with sem:
                    _time.sleep(0.025)

            return _run

        res = rvp._benchmark_ocr_worker_sweep(frames, _factory_plateau, (1, 2, 4, 6))
        self.assertEqual(res["optimal_workers"], 2)
        self.assertIn("1", res["worker_sweep"])
        self.assertIn("2", res["worker_sweep"])
        self.assertIn("4", res["worker_sweep"])
        self.assertNotIn("6", res["worker_sweep"])
        self.assertLess(res["effective_s"], res["single_s"])

        # 2. Gracefully stops & returns valid optimum when worker #2 fails (simulated OOM)
        built = 0

        def _factory_oom():
            nonlocal built
            built += 1
            if built >= 2:
                raise RuntimeError("simulated VRAM OOM")
            return lambda _img: _time.sleep(0.002)

        res_oom = rvp._benchmark_ocr_worker_sweep(frames, _factory_oom, (1, 2, 4))
        self.assertEqual(res_oom["optimal_workers"], 1)
        self.assertEqual(list(res_oom["worker_sweep"].keys()), ["1"])

    def test_managed_ocr_pool_evicts_idle_and_checked_out_sessions_on_shrink(self) -> None:
        released: list[int] = []
        created_count = 0

        class FakeEngine:
            def __init__(self, idx: int) -> None:
                self.idx = idx
                self.text_det = object()

            def close(self) -> None:
                released.append(self.idx)

        def _factory() -> FakeEngine:
            nonlocal created_count
            created_count += 1
            return FakeEngine(created_count)

        pool = rvp._ManagedRapidOcrPool(
            use_cuda=False,
            resolved_model="server",
            max_sessions=4,
            initial_capacity=3,
            engine_factory=_factory,
        )
        e1 = pool.acquire()
        e2 = pool.acquire()
        e3 = pool.acquire()
        self.assertEqual(created_count, 3)

        # Return e1 so it is idle; shrink_to(1) immediately evicts idle e1, while checked-out
        # e2 and e3 self-evict when released!
        pool.release(e1)
        evicted_idle = pool.shrink_to(1)
        self.assertEqual(evicted_idle, 1)
        self.assertEqual(released, [1])

        pool.release(e2)
        self.assertEqual(released, [1, 2])

        # Last remaining engine (at target capacity 1) stays alive until pool.close()
        pool.release(e3)
        self.assertEqual(released, [1, 2])
        pool.close()
        self.assertEqual(released, [1, 2, 3])

    def test_dynamic_vram_startup_sizing_and_midrun_eviction(self) -> None:
        analyzer, entities = rvp.build_analyzer([], include_person=False)
        events: list[dict[str, object]] = []
        pool_calls: list[tuple[str, int]] = []
        orig_grow = rvp._ManagedRapidOcrPool.grow_to
        orig_shrink = rvp._ManagedRapidOcrPool.shrink_to

        def _spy_grow(self, n: int) -> int:
            pool_calls.append(("grow", n))
            return orig_grow(self, n)

        def _spy_shrink(self, n: int) -> int:
            pool_calls.append(("shrink", n))
            return orig_shrink(self, n)

        # Total 24000 MiB (80% target = 19200 MiB; 88% pressure = 21120 MiB):
        # 1) before first frame: 10000/24000
        # 2) after first frame: 14000/24000 (delta = 4000 MiB/worker -> remaining 5200 -> 1+1 = 2w!)
        # 3) mid-run poll: 22100/24000 (92% >= 88% -> shrink 2w -> 1w!)
        vram_seq = iter([
            (10000.0, 24000.0, 14000.0),
            (14000.0, 24000.0, 10000.0),
            (22100.0, 24000.0, 1900.0),
        ])

        def _fake_vram():
            return next(vram_seq, (22100.0, 24000.0, 1900.0))

        # Advance monotonic clock by +5.0s per call after startup so the 3.0s poll throttle triggers
        clock_state = {"t": 100.0}

        def _fake_mono():
            clock_state["t"] += 5.0
            return clock_state["t"]

        with tempfile.TemporaryDirectory() as td:
            clip = pathlib.Path(td) / "vram_dyn.mp4"
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            vw = cv2.VideoWriter(str(clip), fourcc, 10.0, (320, 180))
            for i in range(4):
                vw.write(np.full((180, 320, 3), i * 60, dtype=np.uint8))
            vw.release()

            with (
                patch.object(rvp, "_lookup_optimal_ocr_workers", return_value=4),
                patch.object(rvp, "_lookup_ocr_vram_mb_per_worker", return_value=None),
                patch.object(rvp, "_query_gpu_vram_mb", side_effect=_fake_vram),
                patch.object(rvp, "extract_ocr_lines", return_value=[]),
                patch.object(rvp._ManagedRapidOcrPool, "grow_to", _spy_grow),
                patch.object(rvp._ManagedRapidOcrPool, "shrink_to", _spy_shrink),
                patch.object(rvp.time, "monotonic", side_effect=_fake_mono),
            ):
                rvp.process_video_frames_parallel(
                    video_path=clip,
                    analyzer=analyzer,
                    entities=entities,
                    ocr_lang="ch+en",
                    padding_px=4,
                    min_score=0.4,
                    sample_fps=2.0,
                    scene_threshold=12.0,
                    no_sample=True,
                    workers=0,
                    preview_frames=False,
                    preview_dir=pathlib.Path(td) / "prev",
                    checkpoint_path=None,
                    resume=False,
                    ocr_engine=rvp.OcrEngine.RAPIDOCR,
                    use_cuda=True,
                    static_mode=rvp.StaticMode.OFF,
                    on_progress=events.append,
                )

        self.assertIn(("grow", 2), pool_calls)
        self.assertIn(("shrink", 1), pool_calls)
        scale_events = [e for e in events if e.get("event") == "vram_scale"]
        self.assertGreaterEqual(len(scale_events), 2)
        self.assertEqual(scale_events[0]["active_workers"], 2)
        self.assertEqual(scale_events[1]["active_workers"], 1)

    def test_deferred_bulk_llm_guard_runs_after_ocr_pool_close_without_microbatching(self) -> None:
        import threading

        analyzer, entities = rvp.build_analyzer([], include_person=False)
        timeline: list[str] = []
        timeline_lock = threading.Lock()
        events: list[dict[str, object]] = []
        find_spans_calls: list[list[str]] = []
        orig_close = rvp._ManagedRapidOcrPool.close
        with_llm_guard_seen: list[bool] = []

        def _spy_lookup(*args, **kwargs):
            with_llm_guard_seen.append(bool(kwargs.get("with_llm_guard", False)))
            return 2

        def _spy_close(self) -> None:
            with timeline_lock:
                timeline.append("pool_close")
            return orig_close(self)

        shared_email_line = "Contact: alex.chan@example.edu.hk"
        shared_secret_line = "Backup phrase: velvet-anchor-92"

        def _fake_ocr(frame_bgr, *args, **kwargs):
            frame_slot = int(round(float(np.mean(frame_bgr)) / 40.0))
            note_line = f"Row note #{frame_slot}"
            with timeline_lock:
                timeline.append(f"ocr_frame:{frame_slot}")
            return [
                (
                    shared_email_line,
                    [
                        rvp.OcrToken(
                            text=shared_email_line,
                            x=10,
                            y=20,
                            w=480,
                            h=24,
                            char_start=0,
                            char_end=len(shared_email_line),
                        )
                    ],
                ),
                (
                    shared_secret_line,
                    [
                        rvp.OcrToken(
                            text=shared_secret_line,
                            x=10,
                            y=60,
                            w=480,
                            h=24,
                            char_start=0,
                            char_end=len(shared_secret_line),
                        )
                    ],
                ),
                (
                    note_line,
                    [
                        rvp.OcrToken(
                            text=note_line,
                            x=10,
                            y=100,
                            w=300,
                            h=24,
                            char_start=0,
                            char_end=len(note_line),
                        )
                    ],
                ),
            ]

        class _FakeBulkGuard:
            def __init__(self) -> None:
                self.batch_lines = 16
                self.spans_found = 0
                self.model = "fake-gemma"
                self.prompt_id = "default"
                self.unparsed_lines = 0

            def find_spans(self, lines: list[str], frame_idx=None, on_batch_progress=None):
                with timeline_lock:
                    timeline.append("find_spans")
                find_spans_calls.append(list(lines))
                if on_batch_progress is not None:
                    on_batch_progress(1, 1, len(lines), len(lines))
                out: dict[str, list[tuple[int, int]]] = {}
                email_start = shared_email_line.index("alex.chan@example.edu.hk")
                secret_start = shared_secret_line.index("velvet-anchor-92")
                for ln in lines:
                    if ln == shared_email_line:
                        # Should be deduplicated against Presidio's EMAIL_ADDRESS detection
                        out[ln] = [(email_start, len(shared_email_line))]
                    elif ln == shared_secret_line:
                        out[ln] = [(secret_start, len(shared_secret_line))]
                        self.spans_found += 1
                    else:
                        out[ln] = []
                return out

        def _guard_factory():
            with timeline_lock:
                timeline.append("guard_factory")
            return _FakeBulkGuard()

        with tempfile.TemporaryDirectory() as td:
            clip = pathlib.Path(td) / "deferred_guard.mp4"
            ckpt = pathlib.Path(td) / "ckpt.jsonl"
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            vw = cv2.VideoWriter(str(clip), fourcc, 10.0, (640, 240))
            for i in range(6):
                vw.write(np.full((240, 640, 3), i * 40, dtype=np.uint8))
            vw.release()

            with (
                patch.object(rvp, "_lookup_optimal_ocr_workers", side_effect=_spy_lookup),
                patch.object(rvp, "_lookup_ocr_vram_mb_per_worker", return_value=None),
                patch.object(rvp, "_query_gpu_vram_mb", return_value=None),
                patch.object(rvp, "extract_ocr_lines", side_effect=_fake_ocr),
                patch.object(rvp._ManagedRapidOcrPool, "close", _spy_close),
            ):
                raw_segs, entity_counts, _ = rvp.process_video_frames_parallel(
                    video_path=clip,
                    analyzer=analyzer,
                    entities=entities,
                    ocr_lang="ch+en",
                    padding_px=4,
                    min_score=0.4,
                    sample_fps=2.0,
                    scene_threshold=12.0,
                    no_sample=True,
                    workers=0,
                    preview_frames=False,
                    preview_dir=pathlib.Path(td) / "prev",
                    checkpoint_path=ckpt,
                    resume=False,
                    ocr_engine=rvp.OcrEngine.RAPIDOCR,
                    use_cuda=True,
                    static_mode=rvp.StaticMode.OFF,
                    llm_guard=None,
                    llm_guard_factory=_guard_factory,
                    llm_guard_sig="fake-gemma|default",
                    on_progress=events.append,
                )

            ckpt_lines = [
                json.loads(line)
                for line in ckpt.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]

        # When llm_guard_factory is used lazily, OCR gets the full OCR-only VRAM budget
        self.assertEqual(with_llm_guard_seen, [False])

        # Exact chronological ordering: ALL OCR frames -> pool_close -> guard_factory -> find_spans
        ocr_indices = [idx for idx, ev in enumerate(timeline) if ev.startswith("ocr_frame:")]
        self.assertEqual(len(ocr_indices), 6)
        pool_close_idx = timeline.index("pool_close")
        guard_factory_idx = timeline.index("guard_factory")
        find_spans_idx = timeline.index("find_spans")
        self.assertGreater(pool_close_idx, max(ocr_indices))
        self.assertGreater(guard_factory_idx, pool_close_idx)
        self.assertGreater(find_spans_idx, guard_factory_idx)

        # Single bulk find_spans() call with deduplicated unique lines across all 6 frames
        self.assertEqual(len(find_spans_calls), 1)
        unique_sent = find_spans_calls[0]
        self.assertEqual(len(unique_sent), len(set(unique_sent)))
        self.assertEqual(unique_sent.count(shared_email_line), 1)
        self.assertEqual(unique_sent.count(shared_secret_line), 1)
        self.assertEqual(len(unique_sent), 8)  # 2 shared lines + 6 per-frame notes

        # Presidio-covered email must NOT be duplicated as LLM_PII
        self.assertEqual(entity_counts.get("EMAIL_ADDRESS"), 6)
        self.assertEqual(entity_counts.get(rvp.LLM_GUARD_ENTITY), 6)
        self.assertEqual(len(raw_segs), sum(entity_counts.values()))
        self.assertEqual(
            sum(1 for seg in raw_segs if seg.entity_types == [rvp.LLM_GUARD_ENTITY]),
            6,
        )

        # Checkpoint JSONL written AFTER Stage 1b must include both EMAIL_ADDRESS and LLM_PII
        frame_records = ckpt_lines[1:]
        self.assertEqual(len(frame_records), 6)
        for rec in frame_records:
            rec_types = [d["entity_type"] for d in rec["detections"]]
            self.assertEqual(rec_types.count("EMAIL_ADDRESS"), 1)
            self.assertEqual(rec_types.count(rvp.LLM_GUARD_ENTITY), 1)

        # on_progress must emit event="llm_guard" updates (loading, start, batch, done)
        guard_events = [e for e in events if e.get("event") == "llm_guard"]
        self.assertGreaterEqual(len(guard_events), 4)
        self.assertTrue(any(e.get("batch") == 1 and e.get("total_batches") == 1 for e in guard_events))

    def test_benchmark_ocr_worker_sweep_vram_cap_and_coresident_guard_budget(self) -> None:
        import time as _time

        frames = [np.zeros((90, 160, 3), dtype=np.uint8) for _ in range(3)]
        released = 0
        spawned = 0

        class FakeOcr:
            def __init__(self) -> None:
                self.text_det = object()

            def __call__(self, _img):
                _time.sleep(0.005)
                return None

            def close(self) -> None:
                nonlocal released
                released += 1

        def _factory():
            nonlocal spawned
            spawned += 1
            return FakeOcr()

        # Total 24000 MiB; 75% cap = 18000 MiB.
        # Before w=1: 2000; after w=1: 5000 (3000 MiB/w); before w=2: 18500 (77% >= 75% -> cap!)
        seq = iter([
            (2000.0, 24000.0, 22000.0),
            (5000.0, 24000.0, 19000.0),
            (18500.0, 24000.0, 5500.0),
        ])
        with patch.object(rvp, "_query_gpu_vram_mb", side_effect=lambda: next(seq)):
            res = rvp._benchmark_ocr_worker_sweep(
                frames, _factory, (1, 2, 4, 6), use_gpu=True, max_vram_ratio=0.75
            )

        self.assertTrue(res["vram_capped"])
        self.assertEqual(res["optimal_workers"], 1)
        self.assertEqual(res["vram_mb_per_worker"], 3000.0)
        self.assertEqual(res["vram_total_mb"], 24000.0)
        self.assertEqual(spawned, 1)
        self.assertEqual(released, 1)

        # Co-resident budget check: 24576 MiB * 0.80 = 19660.8; minus 1024 baseline - 5500 gemma = 13136.8
        # With 4500 MiB/worker (server) -> safe_cap = 2w (caps 4w -> 2w!)
        safe_w, eff_ms = rvp._compute_guard_safe_ocr_workers(
            optimal_workers=4,
            worker_sweep={"1": 668.0, "2": 512.0, "4": 390.0},
            vram_mb_per_worker=4500.0,
            vram_total_mb=24576.0,
            gemma_vram_mb=5500.0,
        )
        self.assertEqual(safe_w, 2)
        self.assertEqual(eff_ms, 512.0)

        with tempfile.TemporaryDirectory() as td:
            cache_file = pathlib.Path(td) / "hw_cache.json"
            ocr_key = rvp._hardware_profile_key(
                use_gpu=True,
                width=1920,
                height=1080,
                llm_guard_model=rvp.LLM_GUARD_DEFAULT_MODEL,
                resolution_independent=False,
            )
            guard_key = rvp._hardware_profile_key(
                use_gpu=True,
                width=1920,
                height=1080,
                llm_guard_model=rvp.LLM_GUARD_DEFAULT_MODEL,
                resolution_independent=True,
            )
            cache_payload = {
                "schema_version": 1,
                "entries": {
                    ocr_key: {
                        "v5-server": {
                            "optimal_workers": 4,
                            "worker_sweep": {"1": 668.0, "2": 512.0, "4": 390.0},
                            "vram_mb_per_worker": 4500.0,
                            "vram_total_mb": 24576.0,
                            "ocr_sweep_version": 3,
                        }
                    },
                    guard_key: {
                        "llm-guard": {"vram_mb": 5500.0}
                    },
                },
            }
            cache_file.write_text(json.dumps(cache_payload), encoding="utf-8")
            with patch.dict(os.environ, {"VIDEO_PII_BENCHMARK_CACHE": str(cache_file)}):
                self.assertEqual(
                    rvp._lookup_optimal_ocr_workers(
                        rvp.OcrEngine.RAPIDOCR,
                        rvp.OcrModel.SERVER,
                        use_gpu=True,
                        width=1920,
                        height=1080,
                        with_llm_guard=False,
                    ),
                    4,
                )
                self.assertEqual(
                    rvp._lookup_optimal_ocr_workers(
                        rvp.OcrEngine.RAPIDOCR,
                        rvp.OcrModel.SERVER,
                        use_gpu=True,
                        width=1920,
                        height=1080,
                        with_llm_guard=True,
                    ),
                    2,
                )

    def test_vlm_and_audio_use_adk_with_conv_reuse_and_scrubbed_traces(self) -> None:
        from types import SimpleNamespace

        vlm_convs_created = 0
        vlm_convs_closed = 0
        audio_convs_created = 0
        audio_convs_closed = 0

        def _make_fake_factory(kind: str):
            class FakeConv:
                def send_message(self, msg, response_format=None):
                    return {"content": [{"text": '{"has_pii": false, "categories": []}'}]}

                def close(self):
                    nonlocal vlm_convs_closed, audio_convs_closed
                    if kind == "vlm":
                        vlm_convs_closed += 1
                    else:
                        audio_convs_closed += 1

            class FakeEngine:
                def create_conversation(self, **kwargs):
                    nonlocal vlm_convs_created, audio_convs_created
                    if kind == "vlm":
                        vlm_convs_created += 1
                    else:
                        audio_convs_created += 1
                    return FakeConv()

                def close(self):
                    pass

            fake_lm = SimpleNamespace(
                ResponseFormat=SimpleNamespace(json=lambda schema: schema),
                SamplerConfig=lambda **kwargs: kwargs,
                ConstrainedDecodingConfig=lambda **kwargs: kwargs,
                LiteRtLmConstraintProviderType=SimpleNamespace(LL_GUIDANCE="LL_GUIDANCE"),
                ThinkingConfig=lambda **kwargs: kwargs,
                Contents=lambda items: items,
                Content=SimpleNamespace(
                    ImageBytes=lambda b: ("img", b),
                    AudioBytes=lambda b: ("aud", b),
                    Text=lambda t: ("txt", t),
                ),
            )
            return lambda: (FakeEngine(), "litert-lm (gpu/gpu)", fake_lm)

        with tempfile.TemporaryDirectory() as td:
            td_path = pathlib.Path(td)
            # 14 frames so conv_reset_frames=12 must create exactly 2 conversations (1..12, 13..14)
            clip = td_path / "adk_trace_demo.mp4"
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            vw = cv2.VideoWriter(str(clip), fourcc, 10.0, (160, 90))
            for i in range(14):
                vw.write(np.full((90, 160, 3), (i * 15) % 255, dtype=np.uint8))
            vw.release()

            jsonl_path = td_path / "trace.jsonl"
            perfetto_path = td_path / "trace.perfetto.json"

            fake_pcm = np.full(16000 * 2, 1200, dtype=np.int16)
            with rvp._trace_session(
                True, jsonl_path=jsonl_path, perfetto_path=perfetto_path
            ) as (tracer, _, _):
                vlm_rep = rvp.verify_video_with_local_vlm(
                    video_path=clip,
                    mode=rvp.VlmVerifyMode.ALL,
                    conv_reset_frames=12,
                    tracer=tracer,
                    engine_factory=_make_fake_factory("vlm"),
                )
                with patch.object(
                    rvp, "_extract_audio_pcm16", return_value=(fake_pcm, 2.0)
                ):
                    audio_rep = rvp.detect_audio_pii_with_gemma(
                        video_path=clip,
                        ffmpeg_exe="ffmpeg",
                        conv_reset_chunks=12,
                        tracer=tracer,
                        engine_factory=_make_fake_factory("audio"),
                    )

            self.assertEqual(vlm_rep.frames_checked, 14)
            self.assertEqual(vlm_convs_created, 2)
            self.assertEqual(vlm_convs_closed, 2)
            self.assertEqual(audio_rep.chunks_checked, 1)
            self.assertEqual(audio_convs_created, 1)
            self.assertEqual(audio_convs_closed, 1)

            raw_jsonl = jsonl_path.read_text(encoding="utf-8")
            raw_perfetto = perfetto_path.read_text(encoding="utf-8")
            for forbidden in ("iVBOR", "UklGR", "inline_data", "audio_bytes", "image_bytes"):
                self.assertNotIn(forbidden, raw_jsonl)
                self.assertNotIn(forbidden, raw_perfetto)

            records = [json.loads(line) for line in raw_jsonl.splitlines() if line.strip()]
            span_names = {r["name"] for r in records}
            for expected in ("vlm.verify", "vlm.frame", "audio.verify", "audio.chunk"):
                self.assertIn(expected, span_names)
            self.assertTrue(
                any(n.startswith("invoke_agent") for n in span_names),
                f"Expected ADK invoke_agent span in {sorted(span_names)}",
            )
            self.assertTrue(
                any(n.startswith(("call_llm", "generate_content")) for n in span_names),
                f"Expected ADK call_llm/generate_content span in {sorted(span_names)}",
            )

            perfetto_data = json.loads(raw_perfetto)
            events = perfetto_data["traceEvents"]
            adk_names = {e["name"] for e in events if e.get("ph") == "X" and e.get("tid") == 3}
            for expected in ("vlm.verify", "vlm.frame", "audio.verify", "audio.chunk"):
                self.assertIn(expected, adk_names)
            self.assertTrue(any(n.startswith("invoke_agent") for n in adk_names))
            self.assertTrue(
                any(n.startswith(("call_llm", "generate_content")) for n in adk_names)
            )


class TestFiltergraphTimestampPrecision(unittest.TestCase):
    @staticmethod
    def _parse_between(script: str) -> list[tuple[float, float]]:
        return [
            (float(a), float(b))
            for a, b in re.findall(r"between\(t,([0-9.]+),([0-9.]+)\)", script)
        ]

    def test_60fps_single_frame_segments_cover_exact_pts_without_bleed(self) -> None:
        segs = [
            rvp.RedactionSegment(
                x=0, y=683, w=441, h=40, t_start=6.1167, t_end=6.1333, entity_types=["EMAIL_ADDRESS"]
            ),
            rvp.RedactionSegment(
                x=0, y=480, w=286, h=38, t_start=6.1667, t_end=6.1833, entity_types=["EMAIL_ADDRESS"]
            ),
        ]
        script = rvp.build_filtergraph_script(segs, rvp.RedactionMode.BOX)
        bounds = self._parse_between(script)
        self.assertEqual(len(bounds), 2)

        a1, b1 = bounds[0]
        self.assertLess(366 / 60.0, a1)
        self.assertTrue(a1 <= 367 / 60.0 <= b1, f"Frame 367 ({367/60:.6f}) missed [{a1}, {b1}]")
        self.assertGreater(368 / 60.0, b1)

        a2, b2 = bounds[1]
        self.assertLess(369 / 60.0, a2)
        self.assertTrue(a2 <= 370 / 60.0 <= b2, f"Frame 370 ({370/60:.6f}) missed [{a2}, {b2}]")
        self.assertGreater(371 / 60.0, b2)

    def test_zero_start_clamps_and_tiny_interval_stays_ordered(self) -> None:
        segs = [
            rvp.RedactionSegment(
                x=10, y=10, w=100, h=20, t_start=0.0, t_end=0.0167, entity_types=["PERSON"]
            ),
            rvp.RedactionSegment(
                x=10, y=10, w=100, h=20, t_start=1.0, t_end=1.0005, entity_types=["PERSON"]
            ),
        ]
        script = rvp.build_filtergraph_script(segs, rvp.RedactionMode.BOX)
        self.assertIn("between(t,0.000000,", script)
        bounds = self._parse_between(script)
        self.assertEqual(bounds[0][0], 0.0)
        self.assertTrue(bounds[0][0] <= 0.0 <= bounds[0][1])
        self.assertGreater(1 / 60.0, bounds[0][1])
        self.assertLess(bounds[1][0], bounds[1][1])


class TestVlmVerifyCategoryConstraints(unittest.TestCase):
    def test_schema_enum_contains_only_real_pii_categories(self) -> None:
        enum_vals = rvp._VLM_VERIFY_SCHEMA["properties"]["categories"]["items"]["enum"]
        self.assertEqual(
            enum_vals,
            [
                "person_name",
                "student_id",
                "gov_id",
                "email_address",
                "phone_number",
                "username",
                "credit_card",
                "iban",
                "secret_key",
                "address",
                "date_of_birth",
                "ip_address",
                "qr_code",
            ],
        )
        self.assertNotIn("organization_name", enum_vals)
        self.assertNotIn("face", enum_vals)
        face_enum = rvp._build_vlm_verify_schema(redact_faces=True)["properties"]["categories"]["items"]["enum"]
        self.assertIn("face", face_enum)

    def test_non_pii_categories_ignored_and_mixed_categories_filtered(self) -> None:
        from types import SimpleNamespace

        replies = iter(
            [
                {"has_pii": True, "categories": ["organization_name"]},
                {"has_pii": True, "categories": ["organization_name", "person_name"]},
            ]
        )

        class FakeConv:
            def send_message(self, msg, response_format=None):
                return {"content": [{"text": json.dumps(next(replies))}]}

            def close(self):
                pass

        class FakeEngine:
            def create_conversation(self, **kwargs):
                return FakeConv()

            def close(self):
                pass

        fake_lm = SimpleNamespace(
            ResponseFormat=SimpleNamespace(json=lambda schema: schema),
            SamplerConfig=lambda **kwargs: kwargs,
            Contents=lambda items: items,
            Content=SimpleNamespace(ImageBytes=lambda b: b, Text=lambda t: t),
        )

        with tempfile.TemporaryDirectory() as td:
            clip = pathlib.Path(td) / "cat.mp4"
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            vw = cv2.VideoWriter(str(clip), fourcc, 10.0, (160, 90))
            for _ in range(2):
                vw.write(np.full((90, 160, 3), 240, dtype=np.uint8))
            vw.release()

            # First frame only has organization_name -> NOT flagged; second has person_name -> flagged
            rep = rvp.verify_video_with_local_vlm(
                video_path=clip,
                mode=rvp.VlmVerifyMode.ALL,
                engine_factory=lambda: (FakeEngine(), "litert-lm (gpu/gpu)", fake_lm),
            )
        self.assertEqual(rep.frames_checked, 2)
        self.assertFalse(rep.passed)
        self.assertEqual(len(rep.flagged_frames), 1)
        self.assertEqual(rep.flagged_frames[0].frame_idx, 1)
        self.assertEqual(rep.flagged_frames[0].categories, ["person_name"])

        # Pure organization_name reply parses as clean
        self.assertEqual(
            rvp._parse_vlm_reply(
                {"content": [{"text": '{"has_pii": true, "categories": ["organization_name"]}'}]}
            ),
            (False, []),
        )


class TestExpandedPiiRecognizers(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.analyzer, cls.entities = rvp.build_analyzer([], include_person=True)

    def _hits(self, text: str, entity: str) -> list[str]:
        res = self.analyzer.analyze(text=text, language="en", entities=[entity], score_threshold=0.4)
        return [text[r.start : r.end] for r in res]

    def test_hkid_mod11_valid_and_invalid(self) -> None:
        self.assertEqual(self._hits("HKID: A123456(3)", "HKID"), ["A123456(3)"])
        self.assertEqual(self._hits("A1234563", "HKID"), ["A1234563"])
        self.assertEqual(self._hits("HKID: A123456(4)", "HKID"), [])
        self.assertEqual(self._hits("HKID: A123456(0)", "HKID"), [])

    def test_secret_keys_and_env_assignments(self) -> None:
        google_key = "AIza" + "Sy0TestKey" + "1234567890" * 2 + "abcde"
        gh_key = "ghp_" + "Ab12Cd34" * 5
        jwt_tok = "eyJ" + "a" * 16 + ".eyJ" + "b" * 16 + "." + "c" * 16
        self.assertIn(google_key, self._hits(f"KEY={google_key}", "SECRET_KEY"))
        self.assertIn(gh_key, self._hits(f"token {gh_key}", "SECRET_KEY"))
        self.assertIn(jwt_tok, self._hits(f"auth {jwt_tok}", "SECRET_KEY"))
        self.assertTrue(self._hits("DB_PASSWORD=supersecretvalue", "SECRET_KEY"))
        self.assertEqual(self._hits("Normal status line ready", "SECRET_KEY"), [])

    def test_loopback_ip_filtered_in_analyze_ocr_lines(self) -> None:
        line_loop = "Local: 127.0.0.1"
        tok_loop = rvp.OcrToken(text=line_loop, x=10, y=10, w=200, h=22, char_start=0, char_end=len(line_loop))
        dets_loop = rvp._analyze_ocr_lines(
            [(line_loop, [tok_loop])], 800, 600, self.analyzer, self.entities, 2, 0.4
        )
        self.assertEqual([d for d in dets_loop if d.entity_type in ("IP_ADDRESS", "URL")], [])

        line_real = "Client: 192.168.42.19"
        tok_real = rvp.OcrToken(text=line_real, x=10, y=10, w=240, h=22, char_start=0, char_end=len(line_real))
        dets_real = rvp._analyze_ocr_lines(
            [(line_real, [tok_real])], 800, 600, self.analyzer, self.entities, 2, 0.4
        )
        self.assertTrue(any(d.entity_type == "IP_ADDRESS" for d in dets_real))

    def test_ssn_gov_id_dob_and_address(self) -> None:
        self.assertEqual(self._hits("SSN: 123-45-6789", "US_SSN"), ["123-45-6789"])
        self.assertEqual(self._hits("SID: 240123456", "US_SSN"), [])
        self.assertEqual(self._hits("SSN: 000-12-3456", "US_SSN"), [])
        self.assertTrue(self._hits("Passport No: K1234567", "GOV_ID"))
        self.assertTrue(self._hits("DOB: 1998-05-14", "DATE_OF_BIRTH"))
        self.assertEqual(self._hits("Tue 12/22/2026 2:33 PM", "DATE_OF_BIRTH"), [])
        self.assertTrue(self._hits("Address: 123 Nathan Road, Kowloon", "STREET_ADDRESS"))

    def test_benchmark_audio_flag_and_cli_help(self) -> None:
        from types import SimpleNamespace
        from typer.testing import CliRunner

        runner = CliRunner()
        help_res = runner.invoke(rvp.app, ["--help"], env={"COLUMNS": "160"})
        self.assertEqual(help_res.exit_code, 0)
        self.assertIn("--redact-audio", help_res.output)
        self.assertIn("--audio-redact-mode", help_res.output)

        closed = False

        class FakeConv:
            def send_message(self, msg, response_format=None):
                return {"content": [{"text": '{"has_pii": false, "categories": []}'}]}

            def close(self):
                pass

        class FakeEngine:
            def create_conversation(self, **kwargs):
                return FakeConv()

            def close(self):
                nonlocal closed
                closed = True

        fake_lm = SimpleNamespace(
            ResponseFormat=SimpleNamespace(json=lambda s: s),
            SamplerConfig=lambda **kw: kw,
            ConstrainedDecodingConfig=lambda **kw: kw,
            LiteRtLmConstraintProviderType=SimpleNamespace(LL_GUIDANCE="LL_GUIDANCE"),
            ThinkingConfig=lambda **kw: kw,
            Contents=lambda items: items,
            Content=SimpleNamespace(AudioBytes=lambda b: b, Text=lambda t: t),
        )
        with tempfile.TemporaryDirectory() as td:
            clip = pathlib.Path(td) / "aud.mp4"
            cache_file = pathlib.Path(td) / "hw_cache.json"
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            vw = cv2.VideoWriter(str(clip), fourcc, 10.0, (160, 90))
            for _ in range(10):
                vw.write(np.zeros((90, 160, 3), dtype=np.uint8))
            vw.release()
            with (
                patch.dict(os.environ, {"VIDEO_PII_BENCHMARK_CACHE": str(cache_file)}),
                patch.object(
                    rvp,
                    "_build_litert_audio_engine",
                    return_value=(FakeEngine(), "litert-lm (gpu/gpu)", fake_lm),
                ),
                patch.object(
                    rvp,
                    "_extract_audio_chunk_wav_bytes",
                    return_value=rvp._pcm16_to_wav_bytes(np.zeros(48000, dtype=np.int16)),
                ),
            ):
                res = runner.invoke(
                    rvp.app,
                    [str(clip), "--benchmark", "--benchmark-models", "audio"],
                    env={"COLUMNS": "160"},
                )
            self.assertEqual(res.exit_code, 0, res.output)
            self.assertTrue(closed)
            self.assertIn("Local Gemma 4 Audio PII Benchmark", res.output)


if __name__ == "__main__":
    unittest.main()
