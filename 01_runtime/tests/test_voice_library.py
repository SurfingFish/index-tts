import math
import struct
import subprocess
import tempfile
import unittest
import wave
from pathlib import Path

from indextts.app_services.config_manager import ConfigManager
from indextts.app_services.voice_library import VoiceLibraryManager, _find_ffmpeg


def _create_sine_wav(path: Path, duration_sec: float = 2.0, freq: float = 440.0, rate: int = 24000):
    n_samples = int(duration_sec * rate)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        frames = bytearray()
        for i in range(n_samples):
            val = int(16000 * math.sin(2.0 * math.pi * freq * i / rate))
            frames.extend(struct.pack("<h", val))
        wf.writeframes(bytes(frames))


class TestVoiceLibraryE2E(unittest.TestCase):
    def test_save_extract_and_reload_across_restart(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            cfg_file = base / "app_config.json"
            cm1 = ConfigManager(config_path=cfg_file, base_dir=base)
            vm1 = VoiceLibraryManager(cm1)

            # Create sample wav
            wav_src = base / "speaker_a.wav"
            _create_sine_wav(wav_src, duration_sec=2.5, freq=330.0)

            ok1, msg1, vp1 = vm1.add_voice(wav_src, name="播音男声", description="测试音色A")
            self.assertTrue(ok1, msg1)
            self.assertIsNotNone(vp1)
            self.assertGreater(vp1.duration_sec, 2.0)

            # Create sample mp4 video with audio using bundled ffmpeg to test video extraction
            ffmpeg = _find_ffmpeg()
            self.assertIsNotNone(ffmpeg, "Bundled ffmpeg should be available")
            mp4_src = base / "speaker_b.mp4"
            cmd = [
                ffmpeg,
                "-y",
                "-f", "lavfi", "-i", "color=c=black:s=160x120:d=2",
                "-i", str(wav_src),
                "-shortest",
                "-c:v", "mpeg4",
                "-c:a", "aac",
                str(mp4_src),
            ]
            proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            self.assertEqual(proc.returncode, 0, proc.stderr.decode("utf-8", errors="ignore"))

            ok2, msg2, vp2 = vm1.add_voice(mp4_src, name="视频提取女声", description="从MP4自动提取")
            self.assertTrue(ok2, msg2)
            self.assertIsNotNone(vp2)

            # Simulate restart: fresh ConfigManager + VoiceLibraryManager
            cm2 = ConfigManager(config_path=cfg_file, base_dir=base)
            vm2 = VoiceLibraryManager(cm2)
            voices = vm2.list_voices()
            self.assertEqual(len(voices), 2)
            names = {v.name for v in voices}
            self.assertIn("播音男声", names)
            self.assertIn("视频提取女声", names)

            # Verify audio path exists for both
            for v in voices:
                audio_path = vm2.get_voice_audio_path(v.id)
                self.assertIsNotNone(audio_path)
                self.assertTrue(audio_path.exists())

            # Drop a raw wav directly into voice dir -> auto-discovered
            dropped = vm2.voice_dir / "手动放入音色.wav"
            _create_sine_wav(dropped, duration_sec=1.5, freq=520.0)
            voices_after_drop = vm2.list_voices()
            self.assertEqual(len(voices_after_drop), 3)

            # Delete one voice
            ok_del, msg_del = vm2.delete_voice(vp1.id)
            self.assertTrue(ok_del, msg_del)
            self.assertEqual(len(vm2.list_voices()), 2)
            self.assertIsNone(vm2.get_voice_audio_path(vp1.id))


if __name__ == "__main__":
    unittest.main()
