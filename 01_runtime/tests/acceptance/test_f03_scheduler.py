import tempfile
import threading
import time
import unittest
from pathlib import Path

from indextts.app_services.batch_properties import BatchConfigManager
from indextts.app_services.batch_scheduler import BatchTtsScheduler


class SlowFakeScanner:
    def __init__(self, delay_sec: float = 0.35):
        self.delay_sec = delay_sec
        self.active_count = 0
        self.max_concurrent = 0
        self.total_calls = 0
        self._lock = threading.Lock()
        self.started_event = threading.Event()

    def scan_once(self):
        with self._lock:
            self.active_count += 1
            self.total_calls += 1
            self.max_concurrent = max(self.max_concurrent, self.active_count)
        self.started_event.set()
        try:
            time.sleep(self.delay_sec)
            return {"processed": [], "failed": [], "skipped": []}
        finally:
            with self._lock:
                self.active_count -= 1


class TestF03Scheduler(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.prop_file = self.root / "application.properties"
        self.out_dir = self.root / "outputs"
        self.out_dir.mkdir()
        self.cfg = BatchConfigManager(self.prop_file, valid_voices_provider=lambda: {"v1"})
        self.cfg.set_scheduler(enabled=True, interval_sec=0.08, output_dir=str(self.out_dir))

    def tearDown(self):
        self.tmp.cleanup()

    def test_skip_overlap_and_clean_stop(self):
        scanner = SlowFakeScanner(delay_sec=0.35)
        scheduler = BatchTtsScheduler(self.cfg, scanner)

        # Start periodic scheduler (interval 0.08s < scan time 0.35s)
        self.assertTrue(scheduler.start())
        try:
            self.assertTrue(scanner.started_event.wait(timeout=2.0), "Scheduler did not trigger scan")
            # While first batch is still busy, manual non-blocking trigger must skip
            self.assertFalse(scheduler.trigger_once_nonblocking())
            time.sleep(0.30)
        finally:
            stopped = scheduler.stop(timeout=3.0)

        self.assertTrue(stopped)
        status = scheduler.get_status()
        self.assertFalse(status["running"])
        self.assertEqual(scanner.max_concurrent, 1, "Must never run overlapping scan batches")
        self.assertGreaterEqual(status["skipped_overlaps"], 1)
        self.assertGreaterEqual(status["total_runs"], 1)

    def test_disabled_config_does_not_run_scans(self):
        self.cfg.set_scheduler(enabled=False, interval_sec=0.05, output_dir=str(self.out_dir))
        scanner = SlowFakeScanner(delay_sec=0.05)
        scheduler = BatchTtsScheduler(self.cfg, scanner)
        started = scheduler.start()
        try:
            time.sleep(0.18)
        finally:
            scheduler.stop(timeout=2.0)

        self.assertFalse(started)
        self.assertEqual(scanner.total_calls, 0)


if __name__ == "__main__":
    unittest.main()
