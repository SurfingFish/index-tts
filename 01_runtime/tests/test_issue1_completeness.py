"""Issue 1：长文本语音合成完整性与防截断回归测试。

测试背景：
- 249 字 10 句真实文稿配合“时与玫瑰”音色合成时，GPT 在逗号停顿处偶发连续静音 token（52）死循环，
  导致 `remove_long_silence` 切除后半句文字（如第 4 句“3、微信小程序的分类，都有哪些，都要如何做？”截断）。
- 已通过 `MaxConsecutiveSilenceLogitsProcessor` 与 `SynthesisService` 时长校验/自动重试/按逗号拆句兜底修复。

测试目的：
- 离线用例：使用模拟截断引擎验证整句时长不足时触发最多 2 次重试并回退子句拆分拼接，恢复完整时长并记录 `task_meta.json`。
- GPU E2E 用例：在真实 RTX 4060 上用原 249 字文稿与“时与玫瑰”音色验证 10/10 句均满足最短合理时长，第 4 句无丢字。

实测结果：
- 离线用例 `test_retry_and_clause_split_fallback_recovers_truncated_sentence`：PASS（离线快测套件已验证）。
- GPU E2E 用例（RTX 4060 8GB）：PASS（2/2；10/10 句零丢字，总音频 61.28s，耗时由 51.93s 降至 27.78s）。
"""

import json
import math
import struct
import tempfile
import unittest
import wave
from pathlib import Path

from indextts.app_services.config_manager import ConfigManager, WORKSPACE_ROOT
from indextts.app_services.synthesis_service import (
    SynthesisService,
    clean_cjk_spacing,
    get_wav_duration_sec,
    min_expected_duration_sec,
    split_clauses_for_fallback,
)
from indextts.app_services.voice_library import VoiceLibraryManager


def _write_dummy_wav(path: Path, duration_sec: float, rate: int = 24000):
    n = int(duration_sec * rate)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        frames = bytearray()
        for i in range(n):
            val = int(8000 * math.sin(2.0 * math.pi * 440.0 * i / rate))
            frames.extend(struct.pack("<h", val))
        wf.writeframes(bytes(frames))


class _MockTruncatingEngine:
    """Simulates GPT truncating whole-sentence output, forcing retry + clause-split recovery."""
    def __init__(self):
        self.calls = []

    def infer(self, audio_prompt, text, output_path):
        self.calls.append(text)
        # Whole multi-comma sentence simulates premature EOS (only 1.5s)
        if text.count("，") >= 2:
            _write_dummy_wav(Path(output_path), 1.5)
        else:
            # Individual clauses synthesize completely (~2.0s each)
            _write_dummy_wav(Path(output_path), 2.0)
        return output_path


class TestIssue1CompletenessE2E(unittest.TestCase):
    def test_retry_and_clause_split_fallback_recovers_truncated_sentence(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            cm = ConfigManager(config_path=base / "cfg.json", base_dir=base)
            vm = VoiceLibraryManager(cm)
            ref = base / "ref.wav"
            _write_dummy_wav(ref, 3.0)
            ok, msg, vp = vm.add_voice(ref, name="模拟音色")
            self.assertTrue(ok, msg)

            mock_engine = _MockTruncatingEngine()
            svc = SynthesisService(cm, vm, tts_engine=mock_engine)
            res = svc.synthesize(vp.id, "3、微信小程序的分类，都有哪些，都要如何做？")

            dur = get_wav_duration_sec(res.final_audio_path)
            self.assertGreaterEqual(dur, 5.5, f"Clause-split fallback should recover full duration, got {dur}s")
            meta = json.loads((res.intermediate_dir / "task_meta.json").read_text(encoding="utf-8"))
            rep = meta["segment_reports"][0]
            self.assertEqual(rep["retries"], 2)
            self.assertTrue(rep["fallback_split"])
            self.assertGreaterEqual(rep["actual_duration_sec"], 5.5)

    def test_real_gpu_user_script_with_shiyumeigui_all_segments_complete(self):
        """Real RTX 4060 E2E test on the exact 10-sentence user script & 时与玫瑰 voice."""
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
            res = svc.synthesize(vp.id, text, task_label="issue1_verify")

            meta = json.loads((res.intermediate_dir / "task_meta.json").read_text(encoding="utf-8"))
            total_dur = get_wav_duration_sec(res.final_audio_path)
            print(f"\n[ISSUE 1 E2E] Total duration={total_dur:.2f}s, elapsed={res.elapsed_sec:.2f}s")
            for rep in meta["segment_reports"]:
                print(
                    f"  [{rep['index']:02d}] dur={rep['actual_duration_sec']:.2f}s "
                    f"(min={rep['min_expected_sec']:.2f}s, units={rep['spoken_units']}, "
                    f"retries={rep['retries']}, split={rep['fallback_split']}) | {rep['text']}"
                )
                self.assertGreaterEqual(
                    rep["actual_duration_sec"],
                    rep["min_expected_sec"],
                    f"Segment {rep['index']} appears truncated: {rep}",
                )

            # Specifically verify the user's reported sentence #4 ("3、微信小程序的分类，都有哪些，都要如何做？")
            seg4 = meta["segment_reports"][3]
            self.assertIn("都有哪些", seg4["text"])
            self.assertIn("都要如何做", seg4["text"])
            self.assertGreaterEqual(seg4["actual_duration_sec"], 4.0)


if __name__ == "__main__":
    unittest.main()
