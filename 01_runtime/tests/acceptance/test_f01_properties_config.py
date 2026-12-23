import tempfile
import unittest
from pathlib import Path

from indextts.app_services.batch_properties import BatchConfigManager


class TestF01PropertiesConfig(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.prop_file = self.root / "application.properties"
        self.scan_dir_a = self.root / "inbox_a"
        self.scan_dir_b = self.root / "inbox_b"
        self.out_dir = self.root / "outputs"
        self.scan_dir_a.mkdir()
        self.scan_dir_b.mkdir()
        self.valid_voices = {"narrator_zh", "female_soft"}

    def tearDown(self):
        self.tmp.cleanup()

    def test_persist_and_reload_application_properties(self):
        mgr = BatchConfigManager(self.prop_file, valid_voices_provider=lambda: self.valid_voices)
        ok, msg = mgr.set_scheduler(enabled=True, interval_sec=15, output_dir=str(self.out_dir))
        self.assertTrue(ok, msg)

        ok, msg = mgr.set_watch_rule(str(self.scan_dir_a), "narrator_zh")
        self.assertTrue(ok, msg)
        ok, msg = mgr.set_watch_rule(str(self.scan_dir_b), "female_soft")
        self.assertTrue(ok, msg)

        # Must actually persist to application.properties file
        self.assertTrue(self.prop_file.exists())
        raw = self.prop_file.read_text(encoding="utf-8")
        self.assertIn("=", raw)

        # Reload with brand-new instance simulating restart
        reloaded = BatchConfigManager(self.prop_file, valid_voices_provider=lambda: self.valid_voices)
        sched = reloaded.get_scheduler_config()
        self.assertTrue(sched["enabled"])
        self.assertEqual(float(sched["interval_sec"]), 15.0)
        self.assertEqual(Path(sched["output_dir"]).resolve(), self.out_dir.resolve())

        rules = reloaded.get_watch_rules()
        self.assertEqual(len(rules), 2)
        self.assertEqual(rules[str(self.scan_dir_a.resolve())], "narrator_zh")
        self.assertEqual(rules[str(self.scan_dir_b.resolve())], "female_soft")

    def test_reject_unknown_voice_and_invalid_interval(self):
        mgr = BatchConfigManager(self.prop_file, valid_voices_provider=lambda: self.valid_voices)

        ok, _ = mgr.set_watch_rule(str(self.scan_dir_a), "non_existent_voice")
        self.assertFalse(ok)
        self.assertEqual(mgr.get_watch_rules(), {})

        ok, _ = mgr.set_scheduler(enabled=True, interval_sec=0, output_dir=str(self.out_dir))
        self.assertFalse(ok)

        ok, _ = mgr.set_scheduler(enabled=True, interval_sec=-3, output_dir=str(self.out_dir))
        self.assertFalse(ok)

    def test_remove_watch_rule(self):
        mgr = BatchConfigManager(self.prop_file, valid_voices_provider=lambda: self.valid_voices)
        mgr.set_watch_rule(str(self.scan_dir_a), "narrator_zh")
        ok, _ = mgr.remove_watch_rule(str(self.scan_dir_a))
        self.assertTrue(ok)

        reloaded = BatchConfigManager(self.prop_file, valid_voices_provider=lambda: self.valid_voices)
        self.assertEqual(reloaded.get_watch_rules(), {})


if __name__ == "__main__":
    unittest.main()
