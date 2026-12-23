import math
import os
import struct
import tempfile
import unittest
import wave
from pathlib import Path

from indextts.app_services.config_manager import ConfigManager
from indextts.app_services.synthesis_service import SynthesisService
from indextts.app_services.voice_library import VoiceLibraryManager
import webui


def _write_tone_wav(path: Path, duration_sec: float = 1.5, sr: int = 24000) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        frames = bytearray()
        for i in range(int(duration_sec * sr)):
            frames.extend(struct.pack("<h", int(10000 * math.sin(2 * math.pi * 440.0 * i / sr))))
        wf.writeframes(bytes(frames))
    return path


class _DummyEngine:
    def infer(self, ref_audio, text, output_path):
        _write_tone_wav(Path(output_path), duration_sec=1.2)
        return output_path

    def infer_fast(self, ref_audio, text, output_path):
        return self.infer(ref_audio, text, output_path)


class TestF10ControlDashboard(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.prev_prop_env = os.environ.get("INDEXTTS_BATCH_PROPERTIES")
        self.prop_path = self.root / "data" / "application.properties"
        os.environ["INDEXTTS_BATCH_PROPERTIES"] = str(self.prop_path)

        self.cm = ConfigManager(config_path=self.root / "data" / "app_config.json", base_dir=self.root)
        self.vm = VoiceLibraryManager(self.cm)
        res = self.vm.add_voice_detailed(str(_write_tone_wav(self.root / "ref.wav")), name="控制台测试音色")
        self.assertTrue(res.ok, res.summary_message)
        self.svc = SynthesisService(self.cm, self.vm, tts_engine=_DummyEngine())

    def tearDown(self):
        if self.prev_prop_env is None:
            os.environ.pop("INDEXTTS_BATCH_PROPERTIES", None)
        else:
            os.environ["INDEXTTS_BATCH_PROPERTIES"] = self.prev_prop_env
        self.tmp.cleanup()

    def test_dashboard_components_kpi_cards_and_records_table(self):
        demo = webui.build_demo(config_manager=self.cm, voice_library=self.vm, synthesis_service=self.svc)
        try:
            cfg = demo.get_config_file()
            comps = cfg.get("components", [])
            html_values = [
                str(c.get("props", {}).get("value", ""))
                for c in comps
                if c.get("type") == "html"
            ]
            joined_html = "\n".join(html_values)
            # Control dashboard KPI cards & event-driven mode badge present
            self.assertIn("kpi-card", joined_html)
            self.assertTrue("事件驱动" in joined_html or "ReadDirectoryChangesW" in joined_html)

            # Task records table with filtered/completed/failed visibility
            df_headers = [
                c.get("props", {}).get("headers", [])
                for c in comps
                if c.get("type") == "dataframe"
            ]
            self.assertTrue(
                any("状态" in h and "文件名" in h for h in df_headers),
                f"Missing structured task control table headers: {df_headers}",
            )
        finally:
            batch = getattr(demo, "batch_service", None)
            if batch is not None:
                batch.stop_scheduler()
            demo.close()


if __name__ == "__main__":
    unittest.main()
