from __future__ import annotations

import pathlib
import sys
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import redact_video_pii as rvp  # noqa: E402

FIXTURE_FACE_PATH = ROOT / "tests" / "fixtures" / "sample_face.png"


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for candidate in (
        r"C:\Windows\Fonts\msjh.ttc",
        r"C:\Windows\Fonts\mingliu.ttc",
        r"C:\Windows\Fonts\arial.ttf",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
        "/System/Library/Fonts/PingFang.ttc",
    ):
        if pathlib.Path(candidate).is_file():
            return ImageFont.truetype(candidate, size)
    return ImageFont.load_default()


def _draw_text_bgr(
    canvas_bgr: np.ndarray,
    text: str,
    xy: tuple[int, int],
    size: int,
    color_rgb: tuple[int, int, int] = (15, 23, 42),
) -> np.ndarray:
    rgb = cv2.cvtColor(canvas_bgr, cv2.COLOR_BGR2RGB)
    img = Image.fromarray(rgb)
    draw = ImageDraw.Draw(img)
    draw.text(xy, text, fill=color_rgb, font=_load_font(size))
    return cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)


def _write_video(path: pathlib.Path, frames: list[np.ndarray], fps: float = 10.0) -> None:
    h, w = frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    vw = cv2.VideoWriter(str(path), fourcc, fps, (w, h))
    if not vw.isOpened():
        raise RuntimeError(f"Failed to open VideoWriter for {path}")
    for f in frames:
        vw.write(f)
    vw.release()


def _overlaps(seg: rvp.RedactionSegment, box: tuple[int, int, int, int]) -> bool:
    bx1, by1, bx2, by2 = box
    return seg.x < bx2 and (seg.x + seg.w) > bx1 and seg.y < by2 and (seg.y + seg.h) > by1


class TestTileDiffDetection(unittest.TestCase):
    def test_small_12px_email_and_compact_chinese_name_flag_1_to_2_dirty_tiles(self) -> None:
        base = np.full((1080, 1920, 3), 248, dtype=np.uint8)
        base_tile = rvp._prepare_tile_frame(base)

        # Identical frames -> 0 dirty tiles (genuinely static)
        cnt_same, roi_same = rvp._detect_dirty_tiles(base_tile, base_tile, 1920, 1080)
        self.assertEqual(cnt_same, 0)
        self.assertIsNone(roi_same)

        # Small 12px email on 1920x1080 -> MUST flag 1-2 dirty tiles (never falsely skipped)
        email_frame = _draw_text_bgr(
            base.copy(),
            "alex.chan@example.edu.hk",
            xy=(80, 80),
            size=12,
            color_rgb=(37, 99, 235),  # blue text to also exercise BGR max-channel diff
        )
        email_tile = rvp._prepare_tile_frame(email_frame)
        cnt_email, roi_email = rvp._detect_dirty_tiles(base_tile, email_tile, 1920, 1080)
        self.assertGreaterEqual(cnt_email, 1)
        self.assertLessEqual(cnt_email, 2)
        self.assertIsNotNone(roi_email)
        self.assertNotEqual(roi_email, (0, 0, 1920, 1080))

        # Compact square 3-char Chinese name (陳大文) on 1920x1080 -> MUST flag 1-2 dirty tiles
        zh_frame = _draw_text_bgr(
            base.copy(),
            "陳大文",
            xy=(980, 560),
            size=20,
            color_rgb=(180, 30, 30),
        )
        zh_tile = rvp._prepare_tile_frame(zh_frame)
        cnt_zh, roi_zh = rvp._detect_dirty_tiles(base_tile, zh_tile, 1920, 1080)
        self.assertGreaterEqual(cnt_zh, 1)
        self.assertLessEqual(cnt_zh, 2)
        self.assertIsNotNone(roi_zh)
        self.assertNotEqual(roi_zh, (0, 0, 1920, 1080))


class TestRetroactiveStaticRunBackfill(unittest.TestCase):
    def test_backfills_new_email_but_not_url(self) -> None:
        anchor_det = rvp.FrameDetection(
            x=20, y=20, w=120, h=24, entity_type="VTC_STUDENT_ID", score=0.95
        )
        new_email = rvp.FrameDetection(
            x=400, y=100, w=220, h=26, entity_type="EMAIL_ADDRESS", score=0.99
        )
        new_url = rvp.FrameDetection(
            x=400, y=200, w=260, h=26, entity_type="URL", score=0.90
        )

        frame_map: dict[int, tuple[float, list[rvp.FrameDetection]]] = {
            0: (0.0, [anchor_det]),
            1: (0.1, [rvp.FrameDetection(**anchor_det.__dict__)]),
            2: (0.2, [rvp.FrameDetection(**anchor_det.__dict__)]),
            3: (0.3, [rvp.FrameDetection(**anchor_det.__dict__), new_email, new_url]),
        }
        added = rvp._backfill_static_run_discoveries(frame_map, [(0, 3, [1, 2])])
        self.assertEqual(added, 2)
        for idx in (1, 2):
            types = [d.entity_type for d in frame_map[idx][1]]
            self.assertIn("EMAIL_ADDRESS", types)
            self.assertNotIn("URL", types)
            self.assertEqual(types.count("VTC_STUDENT_ID"), 1)


class TestSingleFrameGapBridging(unittest.TestCase):
    def test_bridges_moving_person_but_skips_unrelated_and_url(self) -> None:
        d_prev_person = rvp.FrameDetection(
            x=100, y=760, w=180, h=30, entity_type="PERSON", score=0.90
        )
        d_next_person = rvp.FrameDetection(
            x=100, y=680, w=180, h=30, entity_type="PERSON", score=0.82
        )
        # Unrelated: too far away horizontally
        d_prev_far = rvp.FrameDetection(
            x=50, y=100, w=120, h=24, entity_type="EMAIL_ADDRESS", score=0.95
        )
        d_next_far = rvp.FrameDetection(
            x=900, y=100, w=120, h=24, entity_type="EMAIL_ADDRESS", score=0.95
        )
        # URL-only: must NOT be bridged
        d_prev_url = rvp.FrameDetection(
            x=300, y=300, w=200, h=24, entity_type="URL", score=0.90
        )
        d_next_url = rvp.FrameDetection(
            x=300, y=280, w=200, h=24, entity_type="URL", score=0.90
        )

        ordered: list[tuple[int, float, list[rvp.FrameDetection]]] = [
            (0, 0.0, [d_prev_person, d_prev_far, d_prev_url]),
            (1, 0.1, []),
            (2, 0.2, [d_next_person, d_next_far, d_next_url]),
        ]
        bridged = rvp._bridge_single_frame_gaps(ordered, width=1280, height=1080)
        self.assertEqual(bridged, 1)
        mid_dets = ordered[1][2]
        self.assertEqual(len(mid_dets), 1)
        self.assertEqual(mid_dets[0].entity_type, "PERSON")
        self.assertEqual((mid_dets[0].x, mid_dets[0].y), (100, 720))
        self.assertAlmostEqual(mid_dets[0].score, 0.82)


class TestStaticModeOff(unittest.TestCase):
    def test_off_mode_ocrs_every_frame_with_zero_skips(self) -> None:
        analyzer, entities = rvp.build_analyzer([], include_person=False)
        with tempfile.TemporaryDirectory() as td:
            clip = pathlib.Path(td) / "identical.mp4"
            ckpt = pathlib.Path(td) / "ckpt.jsonl"
            frame = np.full((180, 320, 3), 240, dtype=np.uint8)
            _write_video(clip, [frame] * 5, fps=10.0)

            with patch.object(rvp, "extract_ocr_lines", return_value=[]) as mock_ocr:
                _, _, meta = rvp.process_video_frames_parallel(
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
                    static_mode=rvp.StaticMode.OFF,
                )
                self.assertEqual(mock_ocr.call_count, 5)
                self.assertEqual(meta.sampled_frames, 5)

            import json

            header = json.loads(ckpt.read_text(encoding="utf-8").splitlines()[0])["header"]
            self.assertEqual(header["static_mode"], "off")
            self.assertEqual(header["detector_version"], 6)


class TestZeroMockDirtyRoiVideo(unittest.TestCase):
    def test_dirty_roi_partial_ocr_keeps_email_and_catches_new_hkid(self) -> None:
        self.assertTrue(FIXTURE_FACE_PATH.is_file(), f"Missing fixture: {FIXTURE_FACE_PATH}")
        face_img = cv2.imread(str(FIXTURE_FACE_PATH))
        self.assertIsNotNone(face_img)
        face_h, face_w = face_img.shape[:2]

        # Build 1280x720 3-frame synthetic video:
        # F0: email top-left + static face bottom-right
        # F1: ONLY bottom-right portrait shifts by 12px (webcam motion)
        # F2: ONLY new valid HKID A123456(3) appears in middle-right
        base = np.full((720, 1280, 3), 248, dtype=np.uint8)
        f0 = _draw_text_bgr(base.copy(), "Email: alex.chan@example.edu.hk", xy=(36, 36), size=28)
        f0_face_x, f0_face_y = 1280 - face_w - 48, 720 - face_h - 40
        f0[f0_face_y : f0_face_y + face_h, f0_face_x : f0_face_x + face_w] = face_img

        f1 = _draw_text_bgr(base.copy(), "Email: alex.chan@example.edu.hk", xy=(36, 36), size=28)
        f1_face_x, f1_face_y = f0_face_x + 12, f0_face_y
        f1[f1_face_y : f1_face_y + face_h, f1_face_x : f1_face_x + face_w] = face_img

        f2 = _draw_text_bgr(f1.copy(), "HKID: A123456(3)", xy=(820, 260), size=30)

        analyzer, entities = rvp.build_analyzer([], include_person=False)

        class _RecordingSpan:
            def __init__(self, name: str, records: list[dict[str, object]]) -> None:
                self._name = name
                self._records = records
                self.attrs: dict[str, object] = {}

            def __enter__(self) -> _RecordingSpan:
                return self

            def __exit__(self, *args: object) -> bool:
                self._records.append({"name": self._name, **self.attrs})
                return False

            def set_attribute(self, key: str, value: object) -> None:
                self.attrs[key] = value

            def end(self, end_time: object = None) -> None:
                self._records.append({"name": self._name, **self.attrs})

        class _RecordingTracer:
            def __init__(self) -> None:
                self.spans: list[dict[str, object]] = []

            def start_as_current_span(self, name: str) -> _RecordingSpan:
                return _RecordingSpan(name, self.spans)

            def start_span(self, name: str, start_time: object = None) -> _RecordingSpan:
                return _RecordingSpan(name, self.spans)

        tracer = _RecordingTracer()
        with tempfile.TemporaryDirectory() as td:
            clip = pathlib.Path(td) / "dirty_roi.mp4"
            _write_video(clip, [f0, f1, f2], fps=10.0)

            raw_segments, entity_counts, meta = rvp.process_video_frames_parallel(
                video_path=clip,
                analyzer=analyzer,
                entities=entities,
                ocr_lang="ch+en",
                padding_px=6,
                min_score=0.4,
                sample_fps=2.0,
                scene_threshold=12.0,
                no_sample=True,
                workers=1,
                preview_frames=False,
                preview_dir=pathlib.Path(td) / "prev",
                checkpoint_path=None,
                resume=False,
                ocr_engine=rvp.OcrEngine.RAPIDOCR,
                ocr_model=rvp.OcrModel.MOBILE,
                use_cuda=False,
                static_mode=rvp.StaticMode.TILE,
                redact_qr=False,
                redact_faces=False,
                tracer=tracer,
            )

        self.assertEqual(meta.total_frames, 3)
        self.assertEqual(meta.sampled_frames, 3)

        # Verify Dirty-ROI ran on frames 1 and 2 (and NOT frame 0)
        ocr_spans = {
            int(s["frame_idx"]): s for s in tracer.spans if s["name"] == "ocr.frame"
        }
        self.assertEqual(set(ocr_spans.keys()), {0, 1, 2})
        self.assertFalse(bool(ocr_spans[0].get("ocr_roi")))
        self.assertTrue(bool(ocr_spans[1].get("ocr_roi")), f"Expected ROI on frame 1: {ocr_spans[1]}")
        self.assertTrue(bool(ocr_spans[2].get("ocr_roi")), f"Expected ROI on frame 2: {ocr_spans[2]}")

        frames_spans = [s for s in tracer.spans if s["name"] == "frames.process"]
        self.assertEqual(len(frames_spans), 1)
        self.assertEqual(frames_spans[0].get("roi_ocr_frames"), 2)
        self.assertEqual(frames_spans[0].get("static_mode"), "tile")

        # Top-left EMAIL_ADDRESS must stay covered on ALL 3 frames (0, 1, 2)
        email_region = (20, 20, 560, 100)
        for frame_idx in (0, 1, 2):
            t_mid = (frame_idx + 0.5) / 10.0
            active_email = [
                s
                for s in raw_segments
                if "EMAIL_ADDRESS" in s.entity_types
                and s.t_start <= t_mid < s.t_end
                and _overlaps(s, email_region)
            ]
            self.assertTrue(
                active_email,
                f"Expected EMAIL_ADDRESS preserved on frame {frame_idx}; segments={raw_segments}",
            )

        # Frame 2 must detect the new valid HKID A123456(3) in middle-right
        self.assertGreaterEqual(entity_counts.get("HKID", 0), 1)
        hkid_region = (780, 240, 1200, 340)
        f2_mid = 2.5 / 10.0
        f2_hkid = [
            s
            for s in raw_segments
            if "HKID" in s.entity_types
            and s.t_start <= f2_mid < s.t_end
            and _overlaps(s, hkid_region)
        ]
        self.assertTrue(
            f2_hkid,
            f"Expected HKID detected on frame 2 in {hkid_region}; segments={raw_segments}",
        )


if __name__ == "__main__":
    unittest.main()
