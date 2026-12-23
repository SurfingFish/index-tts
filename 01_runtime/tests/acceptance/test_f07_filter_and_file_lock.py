import os
import tempfile
import threading
import time
import unittest
from pathlib import Path

from indextts.app_services.batch_properties import BatchConfigManager
from indextts.app_services.batch_scanner import BatchTtsScanner, DEFAULT_MAX_TEXT_CHARS


class TestF07FilterAndFileLock(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.prop_file = self.root / "application.properties"
        self.inbox = self.root / "inbox"
        self.out_dir = self.root / "outputs"
        self.state_file = self.root / "scanner_state.json"
        self.inbox.mkdir()
        self.out_dir.mkdir()

        self.cfg = BatchConfigManager(self.prop_file, valid_voices_provider=lambda: {"v_test"})
        self.cfg.set_scheduler(enabled=True, interval_sec=5, output_dir=str(self.out_dir))
        self.cfg.set_watch_rule(str(self.inbox), "v_test")

    def tearDown(self):
        self.tmp.cleanup()

    def test_filter_zero_byte_and_over_100k_chars_files(self):
        self.assertEqual(DEFAULT_MAX_TEXT_CHARS, 100_000)

        zero_file = self.inbox / "01_zero.txt"
        zero_file.write_bytes(b"")

        huge_file = self.inbox / "02_huge.txt"
        huge_file.write_text("字" * 100_005, encoding="utf-8")

        good_file = self.inbox / "03_good.txt"
        good_file.write_text("正常测试文本。", encoding="utf-8")

        called = []

        def synth(text, voice, out_wav):
            called.append(out_wav.name)
            out_wav.write_bytes(b"RIFF_OK")
            return out_wav

        scanner = BatchTtsScanner(self.cfg, synthesize_fn=synth, state_path=self.state_file)
        res1 = scanner.scan_once()

        self.assertEqual(called, ["03_good.wav"])
        self.assertEqual(len(res1["processed"]), 1)
        self.assertEqual(len(res1.get("filtered", [])), 2)
        self.assertTrue((self.inbox / "done" / "03_good.txt").exists())
        # Filtered files remain untouched in inbox and are not retried on next scan
        self.assertTrue(zero_file.exists())
        self.assertTrue(huge_file.exists())

        records = scanner.get_recent_records()
        statuses = {r["filename"]: r["status"] for r in records}
        self.assertEqual(statuses.get("01_zero.txt"), "filtered")
        self.assertEqual(statuses.get("02_huge.txt"), "filtered")
        self.assertEqual(statuses.get("03_good.txt"), "completed")

        called.clear()
        res2 = scanner.scan_once()
        self.assertEqual(called, [])
        self.assertEqual(len(res2.get("filtered", [])), 0)

    def test_windows_exclusive_lock_blocks_write_delete_move_during_synthesis(self):
        target = self.inbox / "01_locked.txt"
        target.write_text("转换期间不可修改删除或移动。", encoding="utf-8")

        in_synth = threading.Event()
        release_synth = threading.Event()
        observed_current = []

        def slow_synth(text, voice, out_wav):
            observed_current.append(scanner.get_current_file())
            in_synth.set()
            release_synth.wait(timeout=5.0)
            out_wav.write_bytes(b"RIFF_LOCKED_OK")
            return out_wav

        scanner = BatchTtsScanner(self.cfg, synthesize_fn=slow_synth, state_path=self.state_file)
        t = threading.Thread(target=scanner.scan_once)
        t.start()
        self.assertTrue(in_synth.wait(timeout=3.0), "Synth did not start")

        try:
            self.assertIsNotNone(observed_current[0])
            self.assertIn("01_locked.txt", str(observed_current[0]))

            # Attempt to write, delete, and move while locked must fail on Windows
            with self.assertRaises(PermissionError):
                with open(target, "a", encoding="utf-8") as f:
                    f.write("illegal edit")

            with self.assertRaises(PermissionError):
                os.remove(target)

            with self.assertRaises(PermissionError):
                os.rename(target, self.root / "moved.txt")
        finally:
            release_synth.set()
            t.join(timeout=5.0)

        # After synthesis finishes, lock released and file moved cleanly to done/
        self.assertIsNone(scanner.get_current_file())
        self.assertFalse(target.exists())
        self.assertTrue((self.inbox / "done" / "01_locked.txt").exists())
        self.assertTrue((self.out_dir / "01_locked.wav").exists())


if __name__ == "__main__":
    unittest.main()
