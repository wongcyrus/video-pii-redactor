from __future__ import annotations

import json
import pathlib
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import redact_video_pii as rvp  # noqa: E402


def _synthesize_wav_windows(text: str, out_wav: pathlib.Path) -> bool:
    """Synthesize English speech to a 16 kHz mono WAV via Windows System.Speech."""
    if sys.platform != "win32":
        return False
    ps_text = text.replace("'", "''")
    ps_out = str(out_wav).replace("'", "''")
    script = (
        "Add-Type -AssemblyName System.Speech; "
        "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
        "$fmt = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo("
        "16000, [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen, "
        "[System.Speech.AudioFormat.AudioChannel]::Mono); "
        f"$s.SetOutputToWaveFile('{ps_out}', $fmt); "
        f"$s.Speak('{ps_text}'); "
        "$s.Dispose()"
    )
    res = subprocess.run(
        ["powershell", "-NoProfile", "-Command", script],
        capture_output=True,
        text=True,
        timeout=30,
    )
    return res.returncode == 0 and out_wav.is_file() and out_wav.stat().st_size > 1000


def _rms(samples_i16: np.ndarray) -> float:
    if len(samples_i16) == 0:
        return 0.0
    arr = samples_i16.astype(np.float32) / 32768.0
    return float(np.sqrt(np.mean(arr * arr)))


def _tone_1khz_ratio(samples_i16: np.ndarray, sample_rate: int = 16000) -> float:
    """Measure energy ratio near 1000 Hz (950-1050 Hz) via real FFT."""
    if len(samples_i16) < 256:
        return 0.0
    arr = samples_i16.astype(np.float64) / 32768.0
    spec = np.abs(np.fft.rfft(arr)) ** 2
    freqs = np.fft.rfftfreq(len(arr), d=1.0 / sample_rate)
    total = float(np.sum(spec)) or 1e-12
    band = float(np.sum(spec[(freqs >= 950.0) & (freqs <= 1050.0)]))
    return band / total


class TestAudioHelpersUnit(unittest.TestCase):
    def test_segment_audio_speech_chunks_splits_silence_and_long_runs(self) -> None:
        sr = 16000
        # 2.0s tone, 1.2s silence, 5.0s tone
        t1 = np.arange(int(2.0 * sr)) / sr
        burst1 = (np.sin(2 * np.pi * 440 * t1) * 8000).astype(np.int16)
        silence = np.zeros(int(1.2 * sr), dtype=np.int16)
        t2 = np.arange(int(5.0 * sr)) / sr
        burst2 = (np.sin(2 * np.pi * 440 * t2) * 8000).astype(np.int16)
        combined = np.concatenate([burst1, silence, burst2])

        chunks = rvp.segment_audio_speech_chunks(combined, sample_rate=sr)
        self.assertGreaterEqual(len(chunks), 3)
        # First burst stays in 1 chunk around 0..2.12s
        self.assertLessEqual(chunks[0][0], 0.05)
        self.assertGreaterEqual(chunks[0][1], 1.95)
        self.assertLessEqual(chunks[0][1], 2.25)
        # Second 5.0s burst splits into overlapping <= 3.5s chunks
        self.assertTrue(all((t1_ - t0_) <= 4.0 for t0_, t1_ in chunks))
        self.assertGreaterEqual(chunks[-1][1], 8.1)

    def test_build_audio_filtergraph_mute_and_bleep(self) -> None:
        segs = [
            rvp.AudioRedactionSegment(t_start=0.5, t_end=2.5, categories=["email_address"]),
            rvp.AudioRedactionSegment(t_start=4.0, t_end=5.0, categories=["phone_number"]),
        ]
        mute_str, mute_complex = rvp.build_audio_filtergraph(segs, rvp.AudioRedactMode.MUTE)
        self.assertFalse(mute_complex)
        self.assertIn("between(t,0.500000,2.500000)", mute_str)
        self.assertIn("between(t,4.000000,5.000000)", mute_str)
        self.assertIn("volume='if(gt(", mute_str)

        bleep_str, bleep_complex = rvp.build_audio_filtergraph(segs, rvp.AudioRedactMode.BLEEP)
        self.assertTrue(bleep_complex)
        self.assertIn("sine=frequency=1000", bleep_str)
        self.assertIn("0.12*min(1,", bleep_str)
        self.assertIn("amix=inputs=2:duration=first:normalize=0[aout]", bleep_str)


class TestSampleAudioRedactionEndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ffmpeg_exe = rvp.check_ffmpeg_available()
        cls.has_gemma = True
        try:
            rvp.resolve_litert_model_path(rvp.LLM_GUARD_DEFAULT_MODEL)
        except RuntimeError:
            cls.has_gemma = False

        cls._td = tempfile.TemporaryDirectory()
        td_path = pathlib.Path(cls._td.name)
        w1 = td_path / "p1.wav"
        w2 = td_path / "p2.wav"
        ok1 = _synthesize_wav_windows(
            "My name is Alex Rivera and my email is alex at example dot com.", w1
        )
        ok2 = _synthesize_wav_windows(
            "Welcome to this tutorial on local video redaction architecture.", w2
        )
        cls.tts_ok = ok1 and ok2
        if not cls.tts_ok:
            return

        import wave

        def _read_i16(p: pathlib.Path) -> np.ndarray:
            with wave.open(str(p), "rb") as wf:
                return np.frombuffer(wf.readframes(-1), dtype=np.int16).copy()

        p1 = _read_i16(w1)
        p2 = _read_i16(w2)
        sr = 16000
        lead = np.zeros(int(0.3 * sr), dtype=np.int16)
        gap = np.zeros(int(1.2 * sr), dtype=np.int16)
        tail = np.zeros(int(0.3 * sr), dtype=np.int16)
        full = np.concatenate([lead, p1, gap, p2, tail])
        cls.total_sec = len(full) / float(sr)
        cls.p1_span = (0.3, 0.3 + len(p1) / float(sr))
        cls.p2_span = (cls.p1_span[1] + 1.2, cls.p1_span[1] + 1.2 + len(p2) / float(sr))

        full_wav = td_path / "full.wav"
        full_wav.write_bytes(rvp._pcm16_to_wav_bytes(full, sr))
        cls.input_mp4 = td_path / "audio_sample.mp4"
        cmd = [
            cls.ffmpeg_exe,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"color=c=0x1e293b:s=320x240:r=10:d={cls.total_sec:.3f}",
            "-i",
            str(full_wav),
            "-shortest",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "128k",
            str(cls.input_mp4),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        assert res.returncode == 0, f"FFmpeg mux failed: {res.stderr}"

        if cls.has_gemma:
            cls.audio_report = rvp.detect_audio_pii_with_gemma(
                video_path=cls.input_mp4,
                ffmpeg_exe=cls.ffmpeg_exe,
                model=rvp.LLM_GUARD_DEFAULT_MODEL,
                try_gpu=True,
                mode=rvp.AudioRedactMode.MUTE,
            )

    @classmethod
    def tearDownClass(cls) -> None:
        cls._td.cleanup()

    def test_real_gemma_audio_pii_detection_mute_and_bleep(self) -> None:
        if not self.tts_ok:
            self.skipTest("Windows TTS unavailable on this host")
        if not self.has_gemma:
            self.skipTest("Gemma 4 E2B LiteRT-LM model not imported locally")

        rep = self.audio_report
        self.assertGreaterEqual(rep.chunks_checked, 2)
        self.assertGreaterEqual(len(rep.flagged_segments), 1)

        # Phrase 1 (PII) must overlap a flagged segment; Phrase 2 (clean) must NOT!
        p1_start, p1_end = self.p1_span
        p2_start, p2_end = self.p2_span
        p1_hits = [s for s in rep.flagged_segments if s.t_start < p1_end and s.t_end > p1_start]
        self.assertTrue(
            p1_hits,
            f"Expected Phrase 1 {self.p1_span} flagged, got {rep.flagged_segments}",
        )
        all_cats = {c for s in p1_hits for c in s.categories}
        self.assertTrue(
            all_cats & {"person_name", "email_address"},
            f"Expected person_name or email_address in {all_cats}",
        )
        # Check Phrase 2 core (inset 0.35s for +/- padding) is NOT flagged
        p2_hits = [
            s
            for s in rep.flagged_segments
            if s.t_start < (p2_end - 0.35) and s.t_end > (p2_start + 0.35)
        ]
        self.assertEqual(
            p2_hits,
            [],
            f"Clean Phrase 2 {self.p2_span} was falsely flagged: {p2_hits}",
        )

        # AuditReport JSON must never contain raw spoken PII text
        dumped = rep.model_dump_json().lower()
        for forbidden in ("rivera", "example dot com", "welcome to this tutorial"):
            self.assertNotIn(forbidden, dumped)

        # Render MUTE mode and verify Phrase 1 core RMS < 0.005 while Phrase 2 RMS > 0.02
        td_path = pathlib.Path(self._td.name)
        mute_mp4 = td_path / "out_mute.mp4"
        rvp.render_redacted_video(
            ffmpeg_exe=self.ffmpeg_exe,
            input_video=self.input_mp4,
            output_video=mute_mp4,
            segments=[],
            mode=rvp.RedactionMode.BOX,
            encoder="libx264",
            duration_sec=self.total_sec,
            audio_segments=rep.flagged_segments,
            audio_mode=rvp.AudioRedactMode.MUTE,
        )
        mute_pcm, _ = rvp._extract_audio_pcm16(mute_mp4, self.ffmpeg_exe)
        assert mute_pcm is not None
        sr = 16000
        p1_core_mute = mute_pcm[int((p1_start + 0.25) * sr) : int((p1_end - 0.25) * sr)]
        p2_core_mute = mute_pcm[int((p2_start + 0.35) * sr) : int((p2_end - 0.35) * sr)]
        self.assertLess(_rms(p1_core_mute), 0.005, f"Expected muted Phrase 1, got RMS={_rms(p1_core_mute):.4f}")
        self.assertGreater(_rms(p2_core_mute), 0.02, f"Expected audible Phrase 2, got RMS={_rms(p2_core_mute):.4f}")

        # Render BLEEP mode and verify Phrase 1 carries a strong 1 kHz tone while Phrase 2 stays untouched
        bleep_mp4 = td_path / "out_bleep.mp4"
        rvp.render_redacted_video(
            ffmpeg_exe=self.ffmpeg_exe,
            input_video=self.input_mp4,
            output_video=bleep_mp4,
            segments=[],
            mode=rvp.RedactionMode.BOX,
            encoder="libx264",
            duration_sec=self.total_sec,
            audio_segments=rep.flagged_segments,
            audio_mode=rvp.AudioRedactMode.BLEEP,
        )
        bleep_pcm, _ = rvp._extract_audio_pcm16(bleep_mp4, self.ffmpeg_exe)
        assert bleep_pcm is not None
        p1_core_bleep = bleep_pcm[int((p1_start + 0.25) * sr) : int((p1_end - 0.25) * sr)]
        p2_core_bleep = bleep_pcm[int((p2_start + 0.35) * sr) : int((p2_end - 0.35) * sr)]
        self.assertGreater(
            _tone_1khz_ratio(p1_core_bleep, sr),
            0.50,
            f"Expected dominant 1 kHz bleep in Phrase 1, got ratio={_tone_1khz_ratio(p1_core_bleep, sr):.3f}",
        )
        self.assertLess(
            _tone_1khz_ratio(p2_core_bleep, sr),
            0.20,
            f"Expected untouched speech in Phrase 2, got 1 kHz ratio={_tone_1khz_ratio(p2_core_bleep, sr):.3f}",
        )
        self.assertGreater(_rms(p2_core_bleep), 0.02)


if __name__ == "__main__":
    unittest.main()
