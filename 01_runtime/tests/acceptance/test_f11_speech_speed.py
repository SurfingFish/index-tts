import math
import os
import struct
import tempfile
import unittest
import wave
from pathlib import Path

from indextts.app_services.batch_properties import (
    BatchConfigManager,
    SPEECH_SPEED_PRESETS,
)
from indextts.app_services.batch_service import BatchAutomationService, apply_speech_speed_wav
from indextts.app_services.config_manager import ConfigManager
from indextts.app_services.synthesis_service import SynthesisService, get_wav_duration_sec
from indextts.app_services.voice_library import VoiceLibraryManager
import webui


def _write_tone_wav(path: Path, duration_sec: float = 2.0, sr: int = 24000) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        frames = bytearray()
        for i in range(int(duration_sec * sr)):
            frames.extend(struct.pack("<h", int(10000 * math.sin(2 * math.pi * 350.0 * i / sr))))
        wf.writeframes(bytes(frames))
    return path


class _FixedDurEngine:
    def infer(self, ref_audio, text, output_path):
        _write_tone_wav(Path(output_path), duration_sec=2.0)
        return output_path

    def infer_fast(self, ref_audio, text, output_path):
        return self.infer(ref_audio, text, output_path)


class TestF11SpeechSpeed(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.prev_prop = os.environ.get("INDEXTTS_BATCH_PROPERTIES")
        self.prop_path = self.root / "data" / "application.properties"
        os.environ["INDEXTTS_BATCH_PROPERTIES"] = str(self.prop_path)

        self.cm = ConfigManager(config_path=self.root / "data" / "app_config.json", base_dir=self.root)
        self.vm = VoiceLibraryManager(self.cm)
        res = self.vm.add_voice_detailed(str(_write_tone_wav(self.root / "ref.wav")), name="语速测试音色")
        self.assertTrue(res.ok, res.summary_message)
        self.svc = SynthesisService(self.cm, self.vm, tts_engine=_FixedDurEngine())

    def tearDown(self):
        if self.prev_prop is None:
            os.environ.pop("INDEXTTS_BATCH_PROPERTIES", None)
        else:
            os.environ["INDEXTTS_BATCH_PROPERTIES"] = self.prev_prop
        self.tmp.cleanup()

    def test_three_speed_presets_persist_and_reject_invalid(self):
        self.assertIn("comfortable", SPEECH_SPEED_PRESETS)
        self.assertIn("normal", SPEECH_SPEED_PRESETS)
        self.assertIn("slightly_fast", SPEECH_SPEED_PRESETS)
        self.assertLess(SPEECH_SPEED_PRESETS["comfortable"]["factor"], 1.0)
        self.assertEqual(SPEECH_SPEED_PRESETS["normal"]["factor"], 1.0)
        self.assertGreater(SPEECH_SPEED_PRESETS["slightly_fast"]["factor"], 1.0)

        out_dir = self.root / "out"
        out_dir.mkdir()
        mgr = BatchConfigManager(self.prop_path, valid_voices_provider=lambda: {"语速测试音色"})
        # Default is normal
        self.assertEqual(mgr.get_scheduler_config()["speech_speed"], "normal")

        ok, msg = mgr.set_scheduler(True, 10, str(out_dir), speech_speed="comfortable")
        self.assertTrue(ok, msg)

        reloaded = BatchConfigManager(self.prop_path, valid_voices_provider=lambda: {"语速测试音色"})
        self.assertEqual(reloaded.get_scheduler_config()["speech_speed"], "comfortable")
        self.assertAlmostEqual(reloaded.get_scheduler_config()["speech_speed_factor"], 0.90, places=2)

        ok_bad, _ = mgr.set_scheduler(True, 10, str(out_dir), speech_speed="2.5x_distorted")
        self.assertFalse(ok_bad)

    def test_rubberband_speed_adjustment_preserves_sample_rate_and_changes_duration(self):
        src = _write_tone_wav(self.root / "src_2s.wav", duration_sec=2.0)
        out_slow = self.root / "slow.wav"
        out_fast = self.root / "fast.wav"

        apply_speech_speed_wav(src, out_slow, speed_factor=0.90)
        apply_speech_speed_wav(src, out_fast, speed_factor=1.10)

        dur_slow = get_wav_duration_sec(out_slow)
        dur_fast = get_wav_duration_sec(out_fast)
        self.assertGreater(dur_slow, 2.10, f"0.90x should lengthen 2.0s wav, got {dur_slow}s")
        self.assertLess(dur_fast, 1.92, f"1.10x should shorten 2.0s wav, got {dur_fast}s")

        with wave.open(str(out_slow), "rb") as wf:
            self.assertEqual(wf.getframerate(), 24000)
            self.assertEqual(wf.getnchannels(), 1)
            self.assertEqual(wf.getsampwidth(), 2)

    def test_batch_service_and_webui_expose_three_speed_tiers(self):
        watch_dir = self.root / "inbox"
        out_dir = self.root / "batch_out"
        watch_dir.mkdir()
        out_dir.mkdir()

        batch = BatchAutomationService(self.cm, self.vm, self.svc, properties_path=self.prop_path)
        try:
            ok, msg = batch.save_scheduler_settings(True, 10, str(out_dir), speech_speed="comfortable")
            self.assertTrue(ok, msg)
            ok, msg = batch.add_or_update_rule(str(watch_dir), "语速测试音色")
            self.assertTrue(ok, msg)
            (watch_dir / "01_test.txt").write_text("这是一句语速调节集成测试。", encoding="utf-8")

            ok, msg = batch.trigger_manual_scan(wait=True)
            self.assertTrue(ok, msg)
            out_wav = out_dir / "01_test.wav"
            self.assertTrue(out_wav.exists())
            # Source segment is 2.0s -> at 0.90x should be ~2.22s
            self.assertGreater(get_wav_duration_sec(out_wav), 2.10)
        finally:
            batch.stop_scheduler()

        demo = webui.build_demo(config_manager=self.cm, voice_library=self.vm, synthesis_service=self.svc)
        try:
            cfg = demo.get_config_file()
            radios = [c for c in cfg.get("components", []) if c.get("type") == "radio"]
            found = False
            for r in radios:
                choices_str = str(r.get("props", {}).get("choices", ""))
                if "正常倍速" in choices_str and "听着能跟上" in choices_str and "稍快" in choices_str:
                    found = True
                    break
            self.assertTrue(found, "WebUI Tab 4 must expose the three speech speed tier radio options")
        finally:
            if getattr(demo, "batch_service", None) is not None:
                demo.batch_service.stop_scheduler()
            demo.close()


if __name__ == "__main__":
    unittest.main()
