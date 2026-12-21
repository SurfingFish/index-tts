"""Issue 2：极速模式合成提速与零回归完整性测试。

测试背景：
- 原 249 字 10 句文稿合成耗时 51.93s，主要瓶颈为逐句重复加载 tokenizer/参考音色特征及固定 `num_beams=3` 搜索。
- 已新增参考音色 `cond_mel` GPU 缓存、`torch.inference_mode()`、`infer_fast()`（单束采样）及 WebUI 极速/精细模式切换。

测试目的：
- GPU E2E 用例：验证 `fast_mode=True` 在真实 249 字文稿上总耗时 < 25s、RTF < 0.45、`cond_mel` 缓存命中（长度 1），
  且 10/10 句均满足 `actual_duration_sec >= min_expected_sec`（无丢字回归）。
- UI 构建用例：验证带模式切换控件的 `webui.build_demo()` 可正常构建 Gradio 应用。

实测结果：
- RTX 4060 8GB 实测 PASS（2/2；极速模式耗时 11.88s 生成 58.72s 音频，RTF≈0.20，10/10 句完整无丢字；WebUI 构建通过）。
"""

import json
import tempfile
import unittest
from pathlib import Path

from indextts.app_services.config_manager import ConfigManager, WORKSPACE_ROOT
from indextts.app_services.synthesis_service import SynthesisService, get_wav_duration_sec
from indextts.app_services.voice_library import VoiceLibraryManager


class TestIssue2SpeedE2E(unittest.TestCase):
    def test_fast_mode_speedup_and_completeness_on_user_249_char_script(self):
        ref_voice = WORKSPACE_ROOT / "02_data_and_artifacts" / "data" / "voices" / "时与玫瑰_277b8604.wav"
        user_script = WORKSPACE_ROOT / "02_data_and_artifacts" / "data" / "inputs" / "tts_20261219_081418_input.txt"
        self.assertTrue(ref_voice.exists(), f"Missing ref voice: {ref_voice}")
        self.assertTrue(user_script.exists(), f"Missing user script: {user_script}")

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            cm = ConfigManager(config_path=base / "cfg.json", base_dir=base)
            vm = VoiceLibraryManager(cm)
            ok, msg, vp = vm.add_voice(ref_voice, name="时与玫瑰")
            self.assertTrue(ok, msg)

            svc = SynthesisService(cm, vm)
            text = user_script.read_text(encoding="utf-8")

            # Warm up model load first (exclude one-time checkpoint disk load from synthesis timing)
            engine = svc.get_engine()
            res = svc.synthesize(vp.id, text, task_label="issue2_fast", fast_mode=True)

            total_dur = get_wav_duration_sec(res.final_audio_path)
            rtf = res.elapsed_sec / total_dur if total_dur > 0 else 999.0
            meta = json.loads((res.intermediate_dir / "task_meta.json").read_text(encoding="utf-8"))

            print(
                f"\n[ISSUE 2 FAST E2E] Audio={total_dur:.2f}s | Elapsed={res.elapsed_sec:.2f}s "
                f"| RTF={rtf:.3f} (vs baseline 51.93s -> {51.93 / res.elapsed_sec:.2f}x faster)"
            )
            for rep in meta["segment_reports"]:
                print(
                    f"  [{rep['index']:02d}] dur={rep['actual_duration_sec']:.2f}s "
                    f"(min={rep['min_expected_sec']:.2f}s, retries={rep['retries']}, split={rep['fallback_split']}) | {rep['text']}"
                )
                self.assertGreaterEqual(
                    rep["actual_duration_sec"],
                    rep["min_expected_sec"],
                    f"Segment {rep['index']} truncated in fast mode: {rep}",
                )

            # Verify conditioning cache was populated once for this voice
            self.assertEqual(len(engine._cond_mel_cache), 1)
            # Verify dramatic speedup vs original 51.93s
            self.assertLess(res.elapsed_sec, 25.0, f"Expected fast mode < 25s, got {res.elapsed_sec}s")
            self.assertLess(rtf, 0.45, f"Expected RTF < 0.45, got {rtf:.3f}")

    def test_webui_with_speed_toggle_builds(self):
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
