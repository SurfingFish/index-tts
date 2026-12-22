import math
import struct
import tempfile
import threading
import time
import unittest
import wave
from pathlib import Path

from indextts.app_services.batch_service import BatchAutomationService
from indextts.app_services.config_manager import ConfigManager
from indextts.app_services.synthesis_service import SynthesisService
from indextts.app_services.voice_library import VoiceLibraryManager


def _write_tone_wav(path: Path, duration_sec: float = 1.5, sample_rate: int = 24000) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    n_frames = int(duration_sec * sample_rate)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        frames = bytearray()
        for i in range(n_frames):
            val = int(12000 * math.sin(2 * math.pi * 440.0 * i / sample_rate))
            frames.extend(struct.pack("<h", val))
        wf.writeframes(bytes(frames))
    return path


class _DummyTTSEngine:
    """Offline stand-in for IndexTTS that writes valid PCM WAVs and checks lock exclusivity."""

    def __init__(self):
        self.calls = []
        self._busy = threading.Lock()
        self.overlap_detected = False

    def _run(self, ref_audio: str, text: str, output_path: str):
        if not self._busy.acquire(blocking=False):
            self.overlap_detected = True
        try:
            self.calls.append((ref_audio, text, output_path))
            time.sleep(0.05)
            _write_tone_wav(Path(output_path), duration_sec=max(1.2, len(text) * 0.25))
            return output_path
        finally:
            if self._busy.locked():
                self._busy.release()

    def infer(self, ref_audio: str, text: str, output_path: str):
        return self._run(ref_audio, text, output_path)

    def infer_fast(self, ref_audio: str, text: str, output_path: str):
        return self._run(ref_audio, text, output_path)


class TestF04BatchTtsIntegration(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.cm = ConfigManager(config_path=self.root / "data" / "app_config.json", base_dir=self.root)
        self.vm = VoiceLibraryManager(self.cm)

        # Register one valid reference voice into VoiceLibraryManager
        sample_wav = _write_tone_wav(self.root / "ref_voice.wav", duration_sec=2.0)
        res = self.vm.add_voice_detailed(str(sample_wav), name="播音男声", description="测试音色")
        self.assertTrue(res.ok, res.summary_message)
        self.voice_name = res.profile.name

        self.engine = _DummyTTSEngine()
        self.svc = SynthesisService(self.cm, self.vm, tts_engine=self.engine)
        self.infer_lock = threading.Lock()

        self.prop_path = self.root / "data" / "application.properties"
        self.watch_dir = self.root / "watch_inbox"
        self.batch_out = self.root / "batch_outputs"
        self.watch_dir.mkdir()
        self.batch_out.mkdir()

    def tearDown(self):
        self.tmp.cleanup()

    def test_end_to_end_batch_service_uses_synthesis_service_and_shared_lock(self):
        batch = BatchAutomationService(
            config_manager=self.cm,
            voice_library=self.vm,
            synthesis_service=self.svc,
            infer_lock=self.infer_lock,
            properties_path=self.prop_path,
        )
        try:
            ok, msg = batch.save_scheduler_settings(enabled=True, interval_sec=10, output_dir=str(self.batch_out))
            self.assertTrue(ok, msg)
            ok, msg = batch.add_or_update_rule(str(self.watch_dir), self.voice_name)
            self.assertTrue(ok, msg)

            (self.watch_dir / "02_second.txt").write_text("第二段自动化语音测试。", encoding="utf-8")
            (self.watch_dir / "01_first.txt").write_text("第一段自动化语音测试。", encoding="utf-8")

            # Verify shared infer_lock prevents overlap with manual synthesize
            manual_done = threading.Event()
            manual_err = []

            def manual_call():
                try:
                    with self.infer_lock:
                        self.svc.synthesize(voice_id=self.vm.list_voices()[0].id, text="手动合成并发测试。")
                except Exception as exc:
                    manual_err.append(exc)
                finally:
                    manual_done.set()

            t = threading.Thread(target=manual_call)
            t.start()
            ok, msg = batch.trigger_manual_scan(wait=True)
            t.join(timeout=5.0)

            self.assertTrue(manual_done.is_set())
            self.assertEqual(manual_err, [])
            self.assertTrue(ok, msg)
            self.assertFalse(self.engine.overlap_detected, "Shared infer_lock must prevent GPU overlap")

            # Check batch outputs exist and are valid non-empty WAV files
            wav1 = self.batch_out / "01_first.wav"
            wav2 = self.batch_out / "02_second.wav"
            self.assertTrue(wav1.exists() and wav1.stat().st_size > 100)
            self.assertTrue(wav2.exists() and wav2.stat().st_size > 100)
            with wave.open(str(wav1), "rb") as wf:
                self.assertGreater(wf.getnframes(), 0)

            # Check done/ archive
            self.assertTrue((self.watch_dir / "done" / "01_first.txt").exists())
            self.assertTrue((self.watch_dir / "done" / "02_second.txt").exists())
            self.assertFalse((self.watch_dir / "01_first.txt").exists())

            # Check persistence across new BatchAutomationService instance
            batch2 = BatchAutomationService(
                config_manager=self.cm,
                voice_library=self.vm,
                synthesis_service=self.svc,
                infer_lock=self.infer_lock,
                properties_path=self.prop_path,
            )
            try:
                snap = batch2.get_snapshot()
                self.assertEqual(len(snap["watch_rules_rows"]), 1)
                self.assertEqual(snap["watch_rules_rows"][0][1], self.voice_name)
                self.assertTrue(snap["scheduler_config"]["enabled"])
            finally:
                batch2.stop_scheduler()
        finally:
            batch.stop_scheduler()


if __name__ == "__main__":
    unittest.main()
