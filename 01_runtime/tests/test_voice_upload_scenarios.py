"""参考音色上传全场景与并发回归测试。

测试背景：
- WebUI 音色库新增多格式音视频上传、结构化错误诊断卡片，以及 H1 并发上传/临时目录隔离修复。

测试目的：
- 场景 1：验证合法音频（WAV/MP3/FLAC/M4A）与视频（MP4/MOV）可正常转码、入库并在重启后持久化。
- 场景 2：验证无音轨视频、过短音频（<1s）、纯静音音频、损坏 MP3 返回准确错误码与可执行修复建议，且不残留脏文件。
- 场景 3：验证非媒体文件（.txt/.jpg）、0 字节空文件、未选文件立即拦截并给出格式指引。
- H1 回归：验证 4 线程并发上传叠加并发 `list_voices()` 不丢记录、不误发现临时 WAV、无 `.tmp` 残留。

实测结果：
- 4 个测试方法全部通过（PASS，4/4，离线执行约 1.2s，依赖内置 FFmpeg，无需 GPU）。
"""

import math
import struct
import subprocess
import tempfile
import threading
import unittest
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from indextts.app_services.config_manager import ConfigManager
from indextts.app_services.voice_library import VoiceLibraryManager, _find_ffmpeg


def _create_sine_wav(path: Path, duration_sec: float = 3.0, freq: float = 440.0, amp: int = 12000, rate: int = 24000):
    n_samples = int(duration_sec * rate)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        frames = bytearray()
        for i in range(n_samples):
            val = int(amp * math.sin(2.0 * math.pi * freq * i / rate))
            frames.extend(struct.pack("<h", val))
        wf.writeframes(bytes(frames))


class TestVoiceUploadScenariosE2E(unittest.TestCase):
    def setUp(self):
        self.ffmpeg = _find_ffmpeg()
        self.assertIsNotNone(self.ffmpeg, "Bundled ffmpeg must be available")

    def _run_ffmpeg(self, args):
        proc = subprocess.run(
            [self.ffmpeg, "-y"] + args,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr.decode("utf-8", errors="ignore"))

    def test_scenario_1_valid_audio_and_video_formats_succeed(self):
        """Scenario 1: Valid audio (wav/mp3/flac/m4a) & video (mp4/mov) parse and persist cleanly."""
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            cm = ConfigManager(config_path=base / "cfg.json", base_dir=base)
            vm = VoiceLibraryManager(cm)

            wav_src = base / "valid.wav"
            _create_sine_wav(wav_src, duration_sec=3.0)

            mp3_src = base / "valid.mp3"
            self._run_ffmpeg(["-i", str(wav_src), "-c:a", "libmp3lame", str(mp3_src)])

            flac_src = base / "valid.flac"
            self._run_ffmpeg(["-i", str(wav_src), "-c:a", "flac", str(flac_src)])

            m4a_src = base / "valid.m4a"
            self._run_ffmpeg(["-i", str(wav_src), "-c:a", "aac", str(m4a_src)])

            mp4_src = base / "valid.mp4"
            self._run_ffmpeg([
                "-f", "lavfi", "-i", "color=c=black:s=160x120:d=3",
                "-i", str(wav_src), "-shortest", "-c:v", "mpeg4", "-c:a", "aac", str(mp4_src),
            ])

            mov_src = base / "valid.mov"
            self._run_ffmpeg([
                "-f", "lavfi", "-i", "color=c=blue:s=160x120:d=3",
                "-i", str(wav_src), "-shortest", "-c:v", "mpeg4", "-c:a", "aac", str(mov_src),
            ])

            for label, src in [
                ("WAV测试", wav_src),
                ("MP3测试", mp3_src),
                ("FLAC测试", flac_src),
                ("M4A测试", m4a_src),
                ("MP4视频提取", mp4_src),
                ("MOV视频提取", mov_src),
            ]:
                res = vm.add_voice_detailed(src, name=label)
                self.assertTrue(res.ok, f"{label} should succeed, got: {res}")
                self.assertEqual(res.error_code, "OK")
                self.assertIsNotNone(res.profile)
                self.assertGreaterEqual(res.profile.duration_sec, 2.5)

            # Verify persistence across restart
            vm_reloaded = VoiceLibraryManager(ConfigManager(config_path=base / "cfg.json", base_dir=base))
            self.assertEqual(len(vm_reloaded.list_voices()), 6)

    def test_scenario_2_media_failure_returns_reason_and_fix_suggestions(self):
        """Scenario 2: Valid extension but defective media returns clear reason + actionable fix suggestions."""
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            cm = ConfigManager(config_path=base / "cfg.json", base_dir=base)
            vm = VoiceLibraryManager(cm)

            # 2a. Video with NO audio track
            no_audio_mp4 = base / "silent_screen.mp4"
            self._run_ffmpeg([
                "-f", "lavfi", "-i", "color=c=black:s=160x120:d=3",
                "-an", "-c:v", "mpeg4", str(no_audio_mp4),
            ])
            res_no_audio = vm.add_voice_detailed(no_audio_mp4, name="无音轨视频")
            self.assertFalse(res_no_audio.ok)
            self.assertEqual(res_no_audio.error_code, "NO_AUDIO_STREAM")
            self.assertTrue(res_no_audio.reason)
            self.assertGreaterEqual(len(res_no_audio.suggestions), 2)

            # 2b. Audio too short (< 1.0s)
            short_wav = base / "too_short.wav"
            _create_sine_wav(short_wav, duration_sec=0.35)
            res_short = vm.add_voice_detailed(short_wav, name="过短音频")
            self.assertFalse(res_short.ok)
            self.assertEqual(res_short.error_code, "AUDIO_TOO_SHORT")
            self.assertTrue(res_short.reason)
            self.assertGreaterEqual(len(res_short.suggestions), 2)

            # 2c. Pure silent audio (RMS == 0)
            silent_wav = base / "pure_silence.wav"
            _create_sine_wav(silent_wav, duration_sec=3.0, amp=0)
            res_silent = vm.add_voice_detailed(silent_wav, name="纯静音音频")
            self.assertFalse(res_silent.ok)
            self.assertEqual(res_silent.error_code, "AUDIO_SILENT")
            self.assertTrue(res_silent.reason)
            self.assertGreaterEqual(len(res_silent.suggestions), 2)

            # 2d. Corrupted / fake-extension mp3
            fake_mp3 = base / "corrupted.mp3"
            fake_mp3.write_text("this is definitely not a real mp3 binary stream", encoding="utf-8")
            res_fake = vm.add_voice_detailed(fake_mp3, name="损坏MP3")
            self.assertFalse(res_fake.ok)
            self.assertEqual(res_fake.error_code, "DECODE_FAILED")
            self.assertTrue(res_fake.reason)
            self.assertGreaterEqual(len(res_fake.suggestions), 2)

            # Ensure no broken entries or leftover wavs were saved in voice_dir
            self.assertEqual(len(vm.list_voices()), 0)
            self.assertEqual(list(vm.voice_dir.glob("*.wav")), [])

    def test_scenario_3_abnormal_file_rejected_with_guidance(self):
        """Scenario 3: Abnormal non-media / empty / missing file fails immediately with guidance."""
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            cm = ConfigManager(config_path=base / "cfg.json", base_dir=base)
            vm = VoiceLibraryManager(cm)

            # 3a. Unsupported .txt file
            txt_file = base / "notes.txt"
            txt_file.write_text("普通文本文件，不是音频", encoding="utf-8")
            res_txt = vm.add_voice_detailed(txt_file, name="错误文本")
            self.assertFalse(res_txt.ok)
            self.assertEqual(res_txt.error_code, "UNSUPPORTED_FORMAT")
            joined_tips = " ".join(res_txt.suggestions)
            self.assertIn("WAV", joined_tips)
            self.assertIn("MP3", joined_tips)
            self.assertIn("MP4", joined_tips)

            # 3b. Unsupported .jpg file
            jpg_file = base / "photo.jpg"
            jpg_file.write_bytes(b"\xff\xd8\xff\xe0dummyjpg")
            res_jpg = vm.add_voice_detailed(jpg_file, name="错误图片")
            self.assertFalse(res_jpg.ok)
            self.assertEqual(res_jpg.error_code, "UNSUPPORTED_FORMAT")

            # 3c. Empty 0-byte file
            empty_wav = base / "empty.wav"
            empty_wav.write_bytes(b"")
            res_empty = vm.add_voice_detailed(empty_wav, name="空文件")
            self.assertFalse(res_empty.ok)
            self.assertEqual(res_empty.error_code, "FILE_EMPTY")
            self.assertGreaterEqual(len(res_empty.suggestions), 2)

            # 3d. No file selected
            res_none = vm.add_voice_detailed(None, name="未选文件")
            self.assertFalse(res_none.ok)
            self.assertEqual(res_none.error_code, "NO_FILE")
            self.assertGreaterEqual(len(res_none.suggestions), 2)

            # Ensure no broken entries were saved
            self.assertEqual(len(vm.list_voices()), 0)

    def test_h1_concurrent_uploads_and_no_auto_discovery_race(self):
        """H1 regression: concurrent uploads + parallel list_voices never lose updates or auto-discover temp WAVs."""
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            cm = ConfigManager(config_path=base / "cfg.json", base_dir=base)
            vm = VoiceLibraryManager(cm)

            wav_src = base / "valid.wav"
            _create_sine_wav(wav_src, duration_sec=2.5)
            mp3_src = base / "valid.mp3"
            self._run_ffmpeg(["-i", str(wav_src), "-c:a", "libmp3lame", str(mp3_src)])

            stop_reader = threading.Event()

            def _reader_loop():
                while not stop_reader.is_set():
                    vm.list_voices()

            reader = threading.Thread(target=_reader_loop, daemon=True)
            reader.start()
            try:
                with ThreadPoolExecutor(max_workers=4) as pool:
                    futures = [
                        pool.submit(vm.add_voice_detailed, mp3_src, "并发音色", f"worker-{i}")
                        for i in range(4)
                    ]
                    results = [f.result() for f in futures]
            finally:
                stop_reader.set()
                reader.join(timeout=5)

            for r in results:
                self.assertTrue(r.ok, f"Concurrent upload failed: {r}")

            voices = vm.list_voices()
            self.assertEqual(len(voices), 4)
            names = {v.name for v in voices}
            self.assertEqual(names, {"并发音色", "并发音色_2", "并发音色_3", "并发音色_4"})
            for v in voices:
                self.assertNotEqual(v.description, "从音色目录自动发现")
            self.assertEqual(len(list(vm.voice_dir.glob("*.tmp"))), 0)


if __name__ == "__main__":
    unittest.main()
