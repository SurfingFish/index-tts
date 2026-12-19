import tempfile
from pathlib import Path
import unittest

from indextts.app_services.config_manager import ConfigManager


class TestConfigManagerE2E(unittest.TestCase):
    def test_persistence_across_restart(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            cfg_file = base / "cfg" / "app_config.json"

            # 1. Cold start initializes defaults & creates folders
            cm1 = ConfigManager(config_path=cfg_file, base_dir=base)
            self.assertTrue(cfg_file.exists())
            for p in cm1.get_resolved_paths().values():
                self.assertTrue(p.exists())

            # 2. Update with custom relative and absolute paths
            custom_out = str((base / "abs_outputs").resolve())
            ok, msg, raw = cm1.update_paths(
                input_dir="custom/in",
                output_dir=custom_out,
                intermediate_dir="custom/mid",
                voice_library_dir="custom/voices",
            )
            self.assertTrue(ok, msg)
            self.assertEqual(raw["input_dir"], "custom/in")
            self.assertEqual(raw["output_dir"], custom_out)

            # 3. Simulate restart: new ConfigManager instance loads persisted values
            cm2 = ConfigManager(config_path=cfg_file, base_dir=base)
            self.assertEqual(cm2.get_raw_paths()["input_dir"], "custom/in")
            self.assertEqual(cm2.get_raw_paths()["output_dir"], custom_out)
            self.assertEqual(cm2.get_raw_paths()["intermediate_dir"], "custom/mid")
            self.assertEqual(cm2.get_raw_paths()["voice_library_dir"], "custom/voices")
            for p in cm2.get_resolved_paths().values():
                self.assertTrue(p.exists())

            # 4. Reject empty path without corrupting saved config
            ok_bad, _, _ = cm2.update_paths("", custom_out, "custom/mid", "custom/voices")
            self.assertFalse(ok_bad)
            self.assertEqual(cm2.get_raw_paths()["input_dir"], "custom/in")

            # 5. Reset defaults
            ok_reset, _, reset_raw = cm2.reset_defaults()
            self.assertTrue(ok_reset)
            self.assertEqual(reset_raw["input_dir"], "data/inputs")


if __name__ == "__main__":
    unittest.main()
