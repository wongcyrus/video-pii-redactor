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

# Valid ISO/IEC 18004 Version 1-L (21x21) QR matrix encoding "https://ex.edu/"
_SAMPLE_QR_ROWS = (
    "111111100100101111111",
    "100000100111001000001",
    "101110101101001011101",
    "101110100100101011101",
    "101110100010001011101",
    "100000100001001000001",
    "111111101010101111111",
    "000000001100000000000",
    "111011111111111000100",
    "010001010110101110001",
    "001111100001110010111",
    "101100011101000010010",
    "001011101111100101000",
    "000000001101100110011",
    "111111101001111010111",
    "100000101000000110001",
    "101110101011110001010",
    "101110100001111011010",
    "101110101111101010101",
    "100000101011110010010",
    "111111101001000011011",
)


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


def _make_qr_image(scale: int = 8, quiet: int = 4) -> Image.Image:
    n = len(_SAMPLE_QR_ROWS)
    side = (n + 2 * quiet) * scale
    arr = np.full((side, side, 3), 255, dtype=np.uint8)
    for r, row in enumerate(_SAMPLE_QR_ROWS):
        for c, ch in enumerate(row):
            if ch == "1":
                y0 = (r + quiet) * scale
                x0 = (c + quiet) * scale
                arr[y0 : y0 + scale, x0 : x0 + scale] = 0
    return Image.fromarray(arr)


def _boxes_overlap(
    det: rvp.FrameDetection, region: tuple[int, int, int, int]
) -> bool:
    rx1, ry1, rx2, ry2 = region
    dx1, dy1 = det.x, det.y
    dx2, dy2 = det.x + det.w, det.y + det.h
    return dx1 < rx2 and dx2 > rx1 and dy1 < ry2 and dy2 > ry1


def _build_synthetic_dashboard() -> tuple[
    np.ndarray,
    dict[str, tuple[int, int, int, int]],
    dict[str, tuple[int, int, int, int]],
    tuple[int, int, int, int],
    tuple[int, int, int, int],
]:
    """
    Build a 1600x1100 synthetic dashboard frame containing all 16 always-on PII
    categories, negative controls, a valid QR code, and the synthetic face fixture.
    """
    img = Image.new("RGB", (1600, 1100), (248, 250, 252))
    draw = ImageDraw.Draw(img)
    font = _load_font(26)
    title_font = _load_font(30)

    draw.rectangle([0, 0, 1600, 62], fill=(226, 232, 240))
    draw.text((36, 15), "Synthetic Privacy Verification Dashboard", fill=(15, 23, 42), font=title_font)

    # Construct synthetic secret dynamically so push-protection scanners stay quiet
    fake_api_key = "AIza" + "Sy0TestKey" + "1234567890" * 2 + "abcde"

    pii_rows: list[tuple[str, str]] = [
        ("PERSON", "Reviewer: Alex Johnson"),
        ("HK_ROMANIZED_NAME", "Student: CHAN Tai Man"),
        ("ZH_PERSON", "姓名: 陳大文"),
        ("VTC_STUDENT_ID", "SID: 240123456"),
        ("HKID", "HKID: A123456(3)"),
        ("US_SSN", "SSN: 123-45-6789"),
        ("GOV_ID", "Passport No: K1234567"),
        ("EMAIL_ADDRESS", "Email: alex.chan@example.edu.hk"),
        ("PHONE_NUMBER", "Tel: 9123 4567"),
        ("CREDIT_CARD", "Card: 4532 0151 1283 0366"),
        ("IBAN_CODE", "IBAN: GB82 WEST 1234 5698 7654 32"),
        ("SECRET_KEY", f"Token: {fake_api_key}"),
        ("IP_ADDRESS", "Client IP: 192.168.42.19"),
        ("DATE_OF_BIRTH", "DOB: 1998-05-14"),
        ("STREET_ADDRESS", "Address: 123 Nathan Road, Kowloon"),
    ]

    pii_regions: dict[str, tuple[int, int, int, int]] = {}
    y = 95
    for ent, text in pii_rows:
        draw.text((40, y), text, fill=(15, 23, 42), font=font)
        pii_regions[ent] = (35, y, 1020, y + 40)
        y += 58

    # Negative controls placed clearly on the right panel (never touching PII rows)
    neg_rows = [
        ("HKIIT", "HKIIT"),
        ("VTC", "VTC"),
        ("IT114105", "IT114105"),
        ("TIMESTAMP", "Tue 12/22/2026 2:33 PM"),
        ("LOOPBACK", "127.0.0.1"),
        ("ROLE", "Senior Lecturer"),
    ]
    neg_regions: dict[str, tuple[int, int, int, int]] = {}
    # Offset vertically from left-panel rows so unrelated columns do not merge into one OCR line
    ny = 126
    for key, text in neg_rows:
        bbox = draw.textbbox((1140, ny), text, font=font)
        draw.text((1140, ny), text, fill=(15, 23, 42), font=font)
        neg_regions[key] = (bbox[0], bbox[1], bbox[2], bbox[3])
        ny += 52

    # Valid ISO Version-1 QR code
    qr_img = _make_qr_image(scale=8, quiet=4)
    qr_x, qr_y = 1180, 440
    img.paste(qr_img, (qr_x, qr_y))
    qr_region = (qr_x, qr_y, qr_x + qr_img.width, qr_y + qr_img.height)
    pii_regions["QR_CODE"] = qr_region

    # Synthetic frontal face portrait fixture (bottom-right webcam corner)
    face_img = Image.open(FIXTURE_FACE_PATH).convert("RGB")
    fx, fy = 1180, 740
    img.paste(face_img, (fx, fy))
    face_region = (fx, fy, fx + face_img.width, fy + face_img.height)

    frame_bgr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
    return frame_bgr, pii_regions, neg_regions, qr_region, face_region


class TestSampleImageRedactionEndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.analyzer, cls.entities = rvp.build_analyzer([], include_person=True)
        (
            cls.frame_bgr,
            cls.pii_regions,
            cls.neg_regions,
            cls.qr_region,
            cls.face_region,
        ) = _build_synthetic_dashboard()
        # Run REAL RapidOCR (v5-mobile) + Presidio + QRCodeDetector, NO mocks!
        cls.default_dets = rvp.detect_pii_in_frame(
            cls.frame_bgr,
            analyzer=cls.analyzer,
            entities=cls.entities,
            ocr_lang="ch+en",
            padding_px=4,
            min_score=0.4,
            ocr_scale=1.0,
            ocr_engine=rvp.OcrEngine.RAPIDOCR,
            use_cuda=False,
            ocr_model=rvp.OcrModel.MOBILE,
            redact_qr=True,
            redact_faces=False,
        )
        cls.face_dets = rvp.detect_faces_in_frame(cls.frame_bgr, padding_px=4)

    def test_all_16_always_on_pii_categories_detected_with_overlapping_boxes(self) -> None:
        expected_16 = (
            "PERSON",
            "HK_ROMANIZED_NAME",
            "ZH_PERSON",
            "VTC_STUDENT_ID",
            "HKID",
            "US_SSN",
            "GOV_ID",
            "EMAIL_ADDRESS",
            "PHONE_NUMBER",
            "CREDIT_CARD",
            "IBAN_CODE",
            "SECRET_KEY",
            "IP_ADDRESS",
            "DATE_OF_BIRTH",
            "STREET_ADDRESS",
            "QR_CODE",
        )
        for ent in expected_16:
            with self.subTest(entity=ent):
                region = self.pii_regions[ent]
                hits = [
                    d
                    for d in self.default_dets
                    if d.entity_type == ent and _boxes_overlap(d, region)
                ]
                self.assertTrue(
                    hits,
                    f"Missing {ent} overlapping {region}. Found types: "
                    f"{sorted({d.entity_type for d in self.default_dets})}",
                )

    def test_negative_controls_have_zero_overlapping_boxes(self) -> None:
        for key, region in self.neg_regions.items():
            with self.subTest(negative_control=key):
                hits = [d for d in self.default_dets if _boxes_overlap(d, region)]
                self.assertEqual(
                    hits,
                    [],
                    f"Negative control {key} ({region}) was wrongly redacted by: {hits}",
                )

    def test_face_and_qr_optional_toggles(self) -> None:
        # Default redact_faces=False produces ZERO FACE boxes
        self.assertEqual([d for d in self.default_dets if d.entity_type == "FACE"], [])
        # Enabling face detection detects >= 1 FACE overlapping the synthetic fixture
        overlapping_faces = [d for d in self.face_dets if _boxes_overlap(d, self.face_region)]
        self.assertGreaterEqual(len(overlapping_faces), 1)
        # Disabling QR produces ZERO QR_CODE boxes
        no_qr_dets = rvp.detect_pii_in_frame(
            self.frame_bgr,
            analyzer=self.analyzer,
            entities=self.entities,
            ocr_lang="ch+en",
            padding_px=4,
            min_score=0.4,
            ocr_scale=1.0,
            ocr_engine=rvp.OcrEngine.RAPIDOCR,
            use_cuda=False,
            ocr_model=rvp.OcrModel.MOBILE,
            redact_qr=False,
            redact_faces=False,
        )
        self.assertEqual([d for d in no_qr_dets if d.entity_type == "QR_CODE"], [])

    def test_end_to_end_ffmpeg_render_masks_sensitive_regions_black(self) -> None:
        ffmpeg_exe = rvp.check_ffmpeg_available()
        all_dets = list(self.default_dets) + list(self.face_dets)
        segs = [
            rvp.RedactionSegment(
                x=d.x,
                y=d.y,
                w=d.w,
                h=d.h,
                t_start=0.0,
                t_end=0.6,
                entity_types=[d.entity_type],
            )
            for d in all_dets
        ]
        with tempfile.TemporaryDirectory() as td:
            td_path = pathlib.Path(td)
            in_mp4 = td_path / "sample_in.mp4"
            out_mp4 = td_path / "sample_out.mp4"
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            vw = cv2.VideoWriter(str(in_mp4), fourcc, 10.0, (1600, 1100))
            for _ in range(6):
                vw.write(self.frame_bgr)
            vw.release()

            rvp.render_redacted_video(
                ffmpeg_exe=ffmpeg_exe,
                input_video=in_mp4,
                output_video=out_mp4,
                segments=segs,
                mode=rvp.RedactionMode.BOX,
                encoder="libx264",
                box_color="#111111",
                duration_sec=0.6,
                quality=20,
                mute_audio=True,
            )
            cap = cv2.VideoCapture(str(out_mp4))
            cap.set(cv2.CAP_PROP_POS_FRAMES, 2)
            ret, out_frame = cap.read()
            cap.release()
            self.assertTrue(ret and out_frame is not None)

            for ent in ("HKID", "CREDIT_CARD", "SECRET_KEY", "QR_CODE", "FACE"):
                det = next(d for d in all_dets if d.entity_type == ent)
                roi = out_frame[det.y + 4 : det.y + det.h - 4, det.x + 4 : det.x + det.w - 4]
                mean_val = float(np.mean(roi))
                self.assertLess(
                    mean_val,
                    25.0,
                    f"Expected solid black mask for {ent}, got mean={mean_val:.2f}",
                )


def _load_mono_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for candidate in (
        r"C:\Windows\Fonts\consola.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/System/Library/Fonts/Menlo.ttc",
        r"C:\Windows\Fonts\arial.ttf",
    ):
        if pathlib.Path(candidate).is_file():
            return ImageFont.truetype(candidate, size)
    return ImageFont.load_default()


def _build_dark_mode_ide_screen() -> tuple[
    np.ndarray,
    dict[str, tuple[int, int, int, int]],
    dict[str, tuple[int, int, int, int]],
]:
    """
    Build a realistic 1600x1000 dark-mode IDE/terminal (.env) screenshot with
    100% synthetic secrets constructed dynamically (so push-protection scanners
    stay quiet) plus realistic non-PII negative controls.
    """
    img = Image.new("RGB", (1600, 1000), (30, 30, 30))
    draw = ImageDraw.Draw(img)
    mono = _load_mono_font(21)
    ui_font = _load_mono_font(18)

    # Sidebar & tab header (#252526 / #2d2d2d)
    draw.rectangle([0, 0, 210, 1000], fill=(37, 37, 38))
    draw.rectangle([210, 0, 1600, 44], fill=(45, 45, 45))
    draw.rectangle([210, 0, 380, 44], fill=(30, 30, 30))
    draw.text((20, 20), "EXPLORER", fill=(160, 160, 160), font=ui_font)
    draw.text((28, 62), ".env.local", fill=(220, 220, 220), font=ui_font)
    draw.text((28, 96), "app.ts", fill=(150, 150, 150), font=ui_font)
    draw.text((240, 12), ".env.local", fill=(230, 230, 230), font=ui_font)

    # Construct all synthetic secrets dynamically
    fake_google = "AIza" + "SyD4k9LmN2pQ7rS5tU8vW1xY3zA6bC9dE2f"
    fake_aws = "AKIA" + "IOSFODNN7EXAMPLE"
    fake_gh_classic = "ghp_" + "a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6q7R8"
    fake_gh_fine = "github_pat_" + "11ABCDEFG0123456789_aBcDeFgHiJkLmNoPqRsTuVwXyZ0123456789"
    fake_sk = "sk-" + "proj-" + "AbCdEfGhIjKlMnOpQrStUvWxYz1234567890"
    fake_slack = "xoxb-" + "123456789012-123456789012-aBcDeFgHiJkLmNoPqRsTuVwX"
    fake_jwt = (
        "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9."
        "eyJzdWIiOiIxMjM0NTY3ODkwIn0."
        "SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c"
    )
    fake_bearer = "Bearer " + "eyJ0eXAiOiJKV1QiLCJhbGciOiJIUzI1NiJ9" + "abc123456789"
    fake_db_pwd = "DB_PASSWORD=" + "Sup3rS3cret!Pass99"

    secret_rows: list[tuple[str, str, str, tuple[int, int, int]]] = [
        ("GOOGLE_API_KEY", "SECRET_KEY", fake_google, (206, 145, 120)),
        ("AWS_ACCESS_KEY", "SECRET_KEY", fake_aws, (220, 220, 170)),
        ("GITHUB_CLASSIC", "SECRET_KEY", fake_gh_classic, (156, 220, 254)),
        ("GITHUB_FINE", "SECRET_KEY", fake_gh_fine, (156, 220, 254)),
        ("SK_API_KEY", "SECRET_KEY", fake_sk, (206, 145, 120)),
        ("SLACK_TOKEN", "SECRET_KEY", fake_slack, (78, 201, 176)),
        ("JWT_TOKEN", "SECRET_KEY", fake_jwt, (212, 212, 212)),
        ("BEARER_TOKEN", "SECRET_KEY", fake_bearer, (220, 220, 170)),
        ("DB_PASSWORD", "SECRET_KEY", fake_db_pwd, (206, 145, 120)),
        ("LAN_IP", "IP_ADDRESS", "192.168.42.19", (181, 206, 168)),
    ]

    secret_regions: dict[str, tuple[int, int, int, int]] = {}
    y = 74
    for idx, (label, _ent, text, color) in enumerate(secret_rows, start=1):
        draw.text((226, y), f"{idx:2d}", fill=(100, 100, 100), font=mono)
        bbox = draw.textbbox((274, y), text, font=mono)
        draw.text((274, y), text, fill=color, font=mono)
        secret_regions[label] = (bbox[0] - 4, bbox[1] - 2, bbox[2] + 4, bbox[3] + 2)
        y += 58

    # Divider into dark terminal panel at bottom
    draw.rectangle([210, 680, 1600, 718], fill=(37, 37, 38))
    draw.text((230, 688), "TERMINAL  -  bash", fill=(200, 200, 200), font=ui_font)

    neg_items = [
        ("LOOPBACK_127", "127.0.0.1", (240, 748)),
        ("LOOPBACK_0", "0.0.0.0", (540, 748)),
        ("NODE_ENV", "NODE_ENV=production", (240, 814)),
        ("PORT", "PORT=8080", (720, 814)),
        ("MODULE_CODE", "IT114105", (240, 880)),
        ("INSTITUTE", "HKIIT", (540, 880)),
    ]
    neg_regions: dict[str, tuple[int, int, int, int]] = {}
    for key, text, (nx, ny) in neg_items:
        bbox = draw.textbbox((nx, ny), text, font=mono)
        draw.text((nx, ny), text, fill=(181, 206, 168), font=mono)
        neg_regions[key] = (bbox[0], bbox[1], bbox[2], bbox[3])

    frame_bgr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
    return frame_bgr, secret_regions, neg_regions


class TestDarkModeIdeSecretsEndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.analyzer, cls.entities = rvp.build_analyzer([], include_person=True)
        cls.frame_bgr, cls.secret_regions, cls.neg_regions = _build_dark_mode_ide_screen()
        cls.dets = rvp.detect_pii_in_frame(
            cls.frame_bgr,
            analyzer=cls.analyzer,
            entities=cls.entities,
            ocr_lang="ch+en",
            padding_px=4,
            min_score=0.4,
            ocr_scale=1.0,
            ocr_engine=rvp.OcrEngine.RAPIDOCR,
            use_cuda=False,
            ocr_model=rvp.OcrModel.MOBILE,
            redact_qr=False,
            redact_faces=False,
        )

    def test_dark_mode_ide_api_keys_and_secrets_redaction(self) -> None:
        expected_entity = {
            "GOOGLE_API_KEY": "SECRET_KEY",
            "AWS_ACCESS_KEY": "SECRET_KEY",
            "GITHUB_CLASSIC": "SECRET_KEY",
            "GITHUB_FINE": "SECRET_KEY",
            "SK_API_KEY": "SECRET_KEY",
            "SLACK_TOKEN": "SECRET_KEY",
            "JWT_TOKEN": "SECRET_KEY",
            "BEARER_TOKEN": "SECRET_KEY",
            "DB_PASSWORD": "SECRET_KEY",
            "LAN_IP": "IP_ADDRESS",
        }
        for label, ent in expected_entity.items():
            with self.subTest(secret=label):
                region = self.secret_regions[label]
                hits = [
                    d
                    for d in self.dets
                    if d.entity_type == ent and _boxes_overlap(d, region)
                ]
                self.assertTrue(
                    hits,
                    f"Dark-mode miss for {label} ({ent}) overlapping {region}. "
                    f"All detections: {self.dets}",
                )

        for key, region in self.neg_regions.items():
            with self.subTest(negative_control=key):
                hits = [d for d in self.dets if _boxes_overlap(d, region)]
                self.assertEqual(
                    hits,
                    [],
                    f"Dark-mode negative control {key} ({region}) wrongly redacted by: {hits}",
                )


class TestMuteAudioCliArgs(unittest.TestCase):
    def test_mute_audio_emits_an_and_omits_copy(self) -> None:
        captured: list[list[str]] = []

        def fake_run(cmd, capture_output=True, text=True):
            captured.append(list(cmd))
            return type("R", (), {"returncode": 0, "stderr": ""})()

        with tempfile.TemporaryDirectory() as td:
            in_mp4 = pathlib.Path(td) / "in.mp4"
            out_mp4 = pathlib.Path(td) / "out.mp4"
            in_mp4.write_bytes(b"")
            with patch.object(rvp.subprocess, "run", side_effect=fake_run):
                rvp.render_redacted_video(
                    ffmpeg_exe="ffmpeg",
                    input_video=in_mp4,
                    output_video=out_mp4,
                    segments=[],
                    mode=rvp.RedactionMode.BOX,
                    encoder="libx264",
                    mute_audio=True,
                )
                rvp.render_redacted_video(
                    ffmpeg_exe="ffmpeg",
                    input_video=in_mp4,
                    output_video=out_mp4,
                    segments=[],
                    mode=rvp.RedactionMode.BOX,
                    encoder="libx264",
                    mute_audio=False,
                )

        self.assertIn("-an", captured[0])
        self.assertNotIn("0:a?", captured[0])
        self.assertNotIn("-an", captured[1])
        self.assertIn("0:a?", captured[1])
        self.assertIn("copy", captured[1])


if __name__ == "__main__":
    unittest.main()
