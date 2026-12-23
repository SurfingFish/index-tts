import tempfile
import time
import unittest
from pathlib import Path

from indextts.app_services.batch_properties import BatchConfigManager
from indextts.app_services.batch_scanner import BatchTtsScanner
from indextts.app_services.batch_scheduler import BatchTtsScheduler
from indextts.app_services.batch_watcher import WindowsDirectoryWatcher


class TestF08EventWatcher(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.prop_file = self.root / "application.properties"
        self.inbox = self.root / "watch_inbox"
        self.out_dir = self.root / "outputs"
        self.state_file = self.root / "scanner_state.json"
        self.inbox.mkdir()
        self.out_dir.mkdir()

        self.cfg = BatchConfigManager(self.prop_file, valid_voices_provider=lambda: {"v1"})
        self.cfg.set_scheduler(enabled=True, interval_sec=30, output_dir=str(self.out_dir))
        self.cfg.set_watch_rule(str(self.inbox), "v1")

    def tearDown(self):
        self.tmp.cleanup()

    def test_startup_initial_scan_then_zero_poll_and_event_triggered_scan(self):
        # Existing file present before startup
        (self.inbox / "01_preexisting.txt").write_text("存量文件测试。", encoding="utf-8")

        processed_names = []

        def synth(text, voice, out_wav):
            processed_names.append(out_wav.name)
            out_wav.write_bytes(b"RIFF_EVENT")
            return out_wav

        scanner = BatchTtsScanner(self.cfg, synthesize_fn=synth, state_path=self.state_file)
        # Use event-driven mode (interval_sec is 30s so polling would never fire within 2s)
        scheduler = BatchTtsScheduler(self.cfg, scanner, use_event_watcher=True, debounce_sec=0.15)
        self.assertTrue(scheduler.start())
        try:
            # 1. Startup initial scan should process preexisting file quickly
            deadline = time.time() + 3.0
            while time.time() < deadline and "01_preexisting.wav" not in processed_names:
                time.sleep(0.05)
            self.assertIn("01_preexisting.wav", processed_names)

            status_idle_1 = scheduler.get_status()
            self.assertEqual(status_idle_1["mode"], "event_driven")
            runs_after_init = status_idle_1["total_runs"]

            # 2. Idle period with no file changes -> 0 extra scans
            time.sleep(0.5)
            self.assertEqual(scheduler.get_status()["total_runs"], runs_after_init)

            # 3. Drop a new .txt file -> OS ReadDirectoryChangesW triggers scan within ~1.5s
            (self.inbox / "02_arrived_later.txt").write_text("事件驱动新文件。", encoding="utf-8")
            deadline = time.time() + 4.0
            while time.time() < deadline and "02_arrived_later.wav" not in processed_names:
                time.sleep(0.05)
            self.assertIn("02_arrived_later.wav", processed_names)
            self.assertTrue((self.inbox / "done" / "02_arrived_later.txt").exists())
            self.assertGreaterEqual(scheduler.get_status().get("watch_events_received", 0), 1)
        finally:
            stopped = scheduler.stop(timeout=3.0)

        self.assertTrue(stopped)
        self.assertFalse(scheduler.get_status()["running"])
        # Direct class existence check
        self.assertTrue(callable(WindowsDirectoryWatcher))


if __name__ == "__main__":
    unittest.main()
