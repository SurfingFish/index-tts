import tempfile
import threading
import time
import unittest
from pathlib import Path

from indextts.app_services.batch_properties import BatchConfigManager
from indextts.app_services.batch_scanner import BatchTtsScanner


class TestF02SerialScanner(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.prop_file = self.root / "application.properties"
        self.configured_dir = self.root / "configured_inbox"
        self.unconfigured_dir = self.root / "unconfigured_inbox"
        self.output_dir = self.root / "outputs"
        self.state_file = self.root / "scanner_state.json"

        self.configured_dir.mkdir()
        self.unconfigured_dir.mkdir()
        self.output_dir.mkdir()

        self.cfg = BatchConfigManager(self.prop_file, valid_voices_provider=lambda: {"voice_alpha"})
        self.cfg.set_scheduler(enabled=True, interval_sec=5, output_dir=str(self.output_dir))
        self.cfg.set_watch_rule(str(self.configured_dir), "voice_alpha")

    def tearDown(self):
        self.tmp.cleanup()

    def test_serial_order_done_archive_and_unconfigured_ignored(self):
        (self.configured_dir / "02_second.txt").write_text("第二段文本", encoding="utf-8")
        (self.configured_dir / "01_first.txt").write_text("第一段文本", encoding="utf-8")
        (self.configured_dir / "ignore_me.md").write_text("非txt文件", encoding="utf-8")
        (self.unconfigured_dir / "00_should_not_run.txt").write_text("未配置目录", encoding="utf-8")

        call_order = []
        active_lock = threading.Lock()
        concurrent_detected = False

        def fake_synth(text: str, voice_name: str, output_wav: Path) -> Path:
            nonlocal concurrent_detected
            if not active_lock.acquire(blocking=False):
                concurrent_detected = True
            try:
                call_order.append((text, voice_name, output_wav.name))
                time.sleep(0.05)
                output_wav.parent.mkdir(parents=True, exist_ok=True)
                output_wav.write_bytes(b"RIFF_FAKE_WAV")
                return output_wav
            finally:
                if active_lock.locked():
                    active_lock.release()

        scanner = BatchTtsScanner(self.cfg, synthesize_fn=fake_synth, state_path=self.state_file)
        res = scanner.scan_once()

        self.assertFalse(concurrent_detected, "Must process strictly one file at a time")
        self.assertEqual([c[0] for c in call_order], ["第一段文本", "第二段文本"])
        self.assertEqual([c[1] for c in call_order], ["voice_alpha", "voice_alpha"])
        self.assertEqual(len(res["processed"]), 2)

        # Outputs generated
        self.assertTrue((self.output_dir / "01_first.wav").exists())
        self.assertTrue((self.output_dir / "02_second.wav").exists())

        # Source .txt moved to done/, original folder has no processed .txt left
        self.assertFalse((self.configured_dir / "01_first.txt").exists())
        self.assertFalse((self.configured_dir / "02_second.txt").exists())
        self.assertTrue((self.configured_dir / "done" / "01_first.txt").exists())
        self.assertTrue((self.configured_dir / "done" / "02_second.txt").exists())

        # Unconfigured dir untouched
        self.assertTrue((self.unconfigured_dir / "00_should_not_run.txt").exists())
        self.assertFalse((self.unconfigured_dir / "done").exists())

        # Second scan should not re-process done/ files
        call_order.clear()
        res2 = scanner.scan_once()
        self.assertEqual(call_order, [])
        self.assertEqual(len(res2["processed"]), 0)

    def test_failed_file_skipped_and_not_retried_infinitely(self):
        (self.configured_dir / "01_empty.txt").write_text("   \n\t ", encoding="utf-8")
        (self.configured_dir / "02_boom.txt").write_text("触发异常", encoding="utf-8")
        (self.configured_dir / "03_good.txt").write_text("正常文本", encoding="utf-8")

        attempts = []

        def flaky_synth(text: str, voice_name: str, output_wav: Path) -> Path:
            attempts.append(text)
            if "异常" in text:
                raise RuntimeError("simulated tts crash")
            output_wav.write_bytes(b"RIFF_OK")
            return output_wav

        scanner = BatchTtsScanner(self.cfg, synthesize_fn=flaky_synth, state_path=self.state_file)
        res1 = scanner.scan_once()

        self.assertEqual(len(res1["processed"]), 1)
        self.assertEqual(len(res1["failed"]), 2)
        self.assertTrue((self.output_dir / "03_good.wav").exists())
        self.assertTrue((self.configured_dir / "done" / "03_good.txt").exists())

        # Second scan must NOT infinitely retry the failed files
        attempts.clear()
        res2 = scanner.scan_once()
        self.assertEqual(attempts, [])
        self.assertEqual(len(res2["processed"]), 0)


if __name__ == "__main__":
    unittest.main()
