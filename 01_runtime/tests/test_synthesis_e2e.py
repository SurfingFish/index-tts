import tempfile
import unittest
import wave
from pathlib import Path

from indextts.app_services.config_manager import ConfigManager, PROJECT_ROOT, WORKSPACE_ROOT
from indextts.app_services.synthesis_service import SynthesisService, parse_sentences, read_text_file
from indextts.app_services.voice_library import VoiceLibraryManager


class TestSynthesisE2E(unittest.TestCase):
    def test_real_gpu_synthesis_and_path_routing(self):
        # Pick an existing real wav as reference speech (supports both legacy and 3-folder layout)
        ref_candidates = []
        for folder in (
            WORKSPACE_ROOT / "02_data_and_artifacts" / "outputs",
            WORKSPACE_ROOT / "outputs",
            WORKSPACE_ROOT / "02_data_and_artifacts" / "data" / "voices",
            WORKSPACE_ROOT / "data" / "voices",
        ):
            if folder.exists():
                ref_candidates.extend(sorted(folder.glob("*.wav")))
        self.assertTrue(ref_candidates, "Expected at least one reference wav in outputs/ or voices/")
        ref_wav = ref_candidates[0]

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            cfg_file = base / "app_config.json"
            cm = ConfigManager(config_path=cfg_file, base_dir=base)
            ok, msg, _ = cm.update_paths(
                input_dir=str(base / "my_inputs"),
                output_dir=str(base / "my_outputs"),
                intermediate_dir=str(base / "my_intermediate"),
                voice_library_dir=str(base / "my_voices"),
            )
            self.assertTrue(ok, msg)

            vm = VoiceLibraryManager(cm)
            ok_v, msg_v, vp = vm.add_voice(ref_wav, name="测试参考音色", description="端到端验证")
            self.assertTrue(ok_v, msg_v)
            self.assertIsNotNone(vp)

            # Create an input text file with 2 sentences
            txt_file = base / "script.txt"
            txt_file.write_text("你好，欢迎使用新版智能配音工作台。今天天气真不错！", encoding="utf-8")
            parsed_text = read_text_file(txt_file)
            self.assertEqual(len(parse_sentences(parsed_text)), 2)

            svc = SynthesisService(cm, vm)
            res = svc.synthesize(
                voice_id=vp.id,
                text="",
                uploaded_text_file=str(txt_file),
                task_label="e2e_demo",
            )

            # Verify input saved
            self.assertTrue(res.saved_input_path.exists())
            self.assertEqual(res.saved_input_path.parent, (base / "my_inputs").resolve())
            self.assertTrue((base / "my_inputs" / f"{res.task_id}_upload.txt").exists())

            # Verify intermediate files saved
            self.assertEqual(len(res.intermediate_files), 2)
            for seg in res.intermediate_files:
                self.assertTrue(seg.exists())
                self.assertGreater(seg.stat().st_size, 1000)
            self.assertTrue((res.intermediate_dir / "task_meta.json").exists())

            # Verify final output wav saved and valid
            self.assertTrue(res.final_audio_path.exists())
            self.assertEqual(res.final_audio_path.parent, (base / "my_outputs").resolve())
            with wave.open(str(res.final_audio_path), "rb") as wf:
                self.assertEqual(wf.getframerate(), 24000)
                duration = wf.getnframes() / float(wf.getframerate())
                self.assertGreater(duration, 1.0)
                print(f"[E2E OK] Generated {res.final_audio_path.name}, duration={duration:.2f}s, elapsed={res.elapsed_sec}s")

    def test_webui_blocks_build(self):
        import webui

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            cm = ConfigManager(config_path=base / "cfg.json", base_dir=base)
            vm = VoiceLibraryManager(cm)
            svc = SynthesisService(cm, vm)
            demo = webui.build_demo(cm, vm, svc)
            self.assertIsNotNone(demo)


if __name__ == "__main__":
    unittest.main()
