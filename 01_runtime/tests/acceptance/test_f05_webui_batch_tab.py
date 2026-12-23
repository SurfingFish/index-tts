import math
import os
import struct
import tempfile
import unittest
import wave
from pathlib import Path

from indextts.app_services.batch_service import BatchAutomationService
from indextts.app_services.config_manager import ConfigManager
from indextts.app_services.synthesis_service import SynthesisService
from indextts.app_services.voice_library import VoiceLibraryManager
import webui


def _write_tone_wav(path: Path, duration_sec: float = 1.5, sample_rate: int = 24000) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    n_frames = int(duration_sec * sample_rate)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        frames = bytearray()
        for i in range(n_frames):
            val = int(10000 * math.sin(2 * math.pi * 440.0 * i / sample_rate))
            frames.extend(struct.pack("<h", val))
        wf.writeframes(bytes(frames))
    return path


class _DummyEngine:
    def infer(self, ref_audio: str, text: str, output_path: str):
        _write_tone_wav(Path(output_path), duration_sec=1.2)
        return output_path

    def infer_fast(self, ref_audio: str, text: str, output_path: str):
        return self.infer(ref_audio, text, output_path)


class TestF05WebuiBatchTab(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.prev_prop_env = os.environ.get("INDEXTTS_BATCH_PROPERTIES")
        self.prop_path = self.root / "data" / "application.properties"
        os.environ["INDEXTTS_BATCH_PROPERTIES"] = str(self.prop_path)

        self.cm = ConfigManager(config_path=self.root / "data" / "app_config.json", base_dir=self.root)
        self.vm = VoiceLibraryManager(self.cm)
        sample_wav = _write_tone_wav(self.root / "ref.wav", duration_sec=2.0)
        res = self.vm.add_voice_detailed(str(sample_wav), name="女声测试", description="WebUI测试音色")
        self.assertTrue(res.ok, res.summary_message)
        self.svc = SynthesisService(self.cm, self.vm, tts_engine=_DummyEngine())

    def tearDown(self):
        if self.prev_prop_env is None:
            os.environ.pop("INDEXTTS_BATCH_PROPERTIES", None)
        else:
            os.environ["INDEXTTS_BATCH_PROPERTIES"] = self.prev_prop_env
        self.tmp.cleanup()

    def test_build_demo_exposes_batch_tab_and_preserves_existing_tabs(self):
        demo = webui.build_demo(config_manager=self.cm, voice_library=self.vm, synthesis_service=self.svc)
        try:
            config_dict = demo.get_config_file()
            tab_labels = [
                comp.get("props", {}).get("label", "")
                for comp in config_dict.get("components", [])
                if comp.get("type") == "tabitem"
            ]
            # Existing 3 tabs preserved
            self.assertTrue(any("语音生成" in lbl for lbl in tab_labels), f"Missing Tab1: {tab_labels}")
            self.assertTrue(any("音色参考库管理" in lbl for lbl in tab_labels), f"Missing Tab2: {tab_labels}")
            self.assertTrue(any("路径与系统配置" in lbl for lbl in tab_labels), f"Missing Tab3: {tab_labels}")
            # New batch automation tab present
            self.assertTrue(any("自动批量" in lbl or "定时" in lbl for lbl in tab_labels), f"Missing Batch Tab: {tab_labels}")

            # Verify batch service handle attached for lifecycle/cleanup and interactive config
            batch = getattr(demo, "batch_service", None)
            self.assertIsInstance(batch, BatchAutomationService)

            watch_dir = self.root / "web_watch"
            out_dir = self.root / "web_out"
            watch_dir.mkdir()
            out_dir.mkdir()

            ok, msg = batch.save_scheduler_settings(enabled=True, interval_sec=12, output_dir=str(out_dir))
            self.assertTrue(ok, msg)
            ok, msg = batch.add_or_update_rule(str(watch_dir), "女声测试")
            self.assertTrue(ok, msg)
            self.assertTrue(self.prop_path.exists())
        finally:
            batch = getattr(demo, "batch_service", None)
            if batch is not None:
                batch.stop_scheduler()
            demo.close()


if __name__ == "__main__":
    unittest.main()
