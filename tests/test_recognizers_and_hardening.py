from __future__ import annotations

import json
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


class TestPostRenderVerification(unittest.TestCase):
    def _write_clip(self, path: pathlib.Path, n_frames: int = 4) -> None:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        vw = cv2.VideoWriter(str(path), fourcc, 10.0, (256, 256))
        for i in range(n_frames):
            # Vary pixel intensity slightly so static-frame reuse never collapses frames
            frame = np.full((256, 256, 3), 230 + (i % 2) * 10, dtype=np.uint8)
            vw.write(frame)
        vw.release()

    def test_audit_report_backward_compatible_default_none(self) -> None:
        report = rvp.AuditReport(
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
                width=256,
                height=256,
                fps=10.0,
                duration_sec=0.4,
                total_frames=4,
                sampled_frames=4,
            ),
            entity_summary={},
            total_redaction_segments=0,
            segments=[],
        )
        self.assertIsNone(report.post_render_verification)

    def test_verify_rendered_video_clean_url_only_passes(self) -> None:
        analyzer, entities = rvp.build_analyzer([], include_person=False)
        line = "Docs portal: https://example.edu.hk/info"
        tok = rvp.OcrToken(text=line, x=20, y=40, w=200, h=20, char_start=0, char_end=len(line))
        with tempfile.TemporaryDirectory() as td:
            clip = pathlib.Path(td) / "clean.mp4"
            self._write_clip(clip, n_frames=4)
            with patch.object(rvp, "extract_ocr_lines", return_value=[(line, [tok])]):
                result = rvp.verify_rendered_video(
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
                )
        self.assertTrue(result.passed)
        self.assertEqual(result.remaining_pii_segments, 0)
        self.assertEqual(result.remaining_entity_summary, {})
        self.assertGreaterEqual(result.url_only_detections, 1)
        payload = result.model_dump_json()
        self.assertNotIn("https://example.edu.hk", payload)

    def test_verify_rendered_video_leaked_pii_fails_and_cli_exits_2(self) -> None:
        from typer.testing import CliRunner

        leak_id = "212345678"
        leak_email = "alex.chan@example.edu.hk"
        line = f"ID: {leak_id}  {leak_email}"
        tok = rvp.OcrToken(text=line, x=20, y=40, w=220, h=24, char_start=0, char_end=len(line))

        analyzer, entities = rvp.build_analyzer([], include_person=False)
        with tempfile.TemporaryDirectory() as td:
            td_path = pathlib.Path(td)
            clip = td_path / "leaked.mp4"
            out_mp4 = td_path / "leaked_redacted.mp4"
            seg_json = td_path / "segments.json"
            self._write_clip(clip, n_frames=5)
            seg_json.write_text("[]", encoding="utf-8")

            with patch.object(rvp, "extract_ocr_lines", return_value=[(line, [tok])]):
                direct = rvp.verify_rendered_video(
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
                )
                self.assertFalse(direct.passed)
                self.assertGreaterEqual(direct.remaining_pii_segments, 1)
                self.assertIn("VTC_STUDENT_ID", direct.remaining_entity_summary)
                self.assertIn("EMAIL_ADDRESS", direct.remaining_entity_summary)
                self.assertNotIn(leak_id, direct.model_dump_json())
                self.assertNotIn(leak_email, direct.model_dump_json())

                runner = CliRunner()
                res = runner.invoke(
                    rvp.app,
                    [
                        str(clip),
                        "-o",
                        str(out_mp4),
                        "--segments-json",
                        str(seg_json),
                        "--verify-output",
                        "--no-gpu",
                        "--workers",
                        "1",
                    ],
                )
            self.assertEqual(res.exit_code, 2, f"Expected exit 2, got {res.exit_code}: {res.output}")
            report_path = td_path / "leaked_redaction_report.json"
            self.assertTrue(report_path.is_file(), "Report must be written before exit(2)")
            report_raw = report_path.read_text(encoding="utf-8")
            self.assertNotIn(leak_id, report_raw)
            self.assertNotIn(leak_email, report_raw)
            data = json.loads(report_raw)
            self.assertFalse(data["post_render_verification"]["passed"])
            self.assertGreaterEqual(data["post_render_verification"]["remaining_pii_segments"], 1)

    def test_cli_help_and_segments_json_verify_pass_with_trace(self) -> None:
        from typer.testing import CliRunner

        runner = CliRunner()
        help_res = runner.invoke(rvp.app, ["--help"])
        self.assertEqual(help_res.exit_code, 0)
        self.assertIn("--verify-output", help_res.output)

        clean_line = "Docs portal: https://example.edu.hk/info"
        tok = rvp.OcrToken(
            text=clean_line, x=20, y=40, w=200, h=20, char_start=0, char_end=len(clean_line)
        )
        with tempfile.TemporaryDirectory() as td:
            td_path = pathlib.Path(td)
            clip = td_path / "ok.mp4"
            out_mp4 = td_path / "ok_redacted.mp4"
            seg_json = td_path / "segments.json"
            trace_jsonl = td_path / "ok_trace.jsonl"
            self._write_clip(clip, n_frames=4)
            seg_json.write_text("[]", encoding="utf-8")

            with patch.object(rvp, "extract_ocr_lines", return_value=[(clean_line, [tok])]):
                res = runner.invoke(
                    rvp.app,
                    [
                        str(clip),
                        "-o",
                        str(out_mp4),
                        "--segments-json",
                        str(seg_json),
                        "--verify-output",
                        "--no-gpu",
                        "--workers",
                        "1",
                        "--trace",
                        "--trace-format",
                        "jsonl",
                        "--trace-output",
                        str(trace_jsonl),
                    ],
                )
            self.assertEqual(res.exit_code, 0, f"Unexpected failure: {res.exit_code}: {res.output}")
            report = json.loads((td_path / "ok_redaction_report.json").read_text(encoding="utf-8"))
            self.assertTrue(report["post_render_verification"]["passed"])
            span_names = [
                json.loads(line)["name"]
                for line in trace_jsonl.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertIn("output.verify", span_names)


if __name__ == "__main__":
    unittest.main()
