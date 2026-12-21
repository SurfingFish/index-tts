"""独立初始化离线烟雾测试。

测试背景：
- 独立初始化基础设施需要零 GPU、零模型权重、零网络的秒级离线回归入口，覆盖核心文本预处理与 CLI 参数校验。

测试目的：
- 验证中文多余空格清洗、发音单元计数及最短合理时长估算。
- 验证多句切分（`parse_sentences`）与长句按逗号兜底拆句（`split_clauses_for_fallback`）。
- 验证 `.txt` 与 `.srt` 字幕文件正文提取（过滤序号与时间戳）。
- 验证 `indextts/cli.py` 在缺少参考音色文件时离线快速报错返回非 0，不触发模型加载。

实测结果：
- 4 个测试方法全部通过（PASS，4/4；并入 `scripts/test_offline.ps1` 共 11/11 PASS，耗时 ~1.7s）。
"""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from indextts.app_services.synthesis_service import (
    clean_cjk_spacing,
    count_spoken_units,
    min_expected_duration_sec,
    parse_sentences,
    read_text_file,
    split_clauses_for_fallback,
)


RUNTIME_DIR = Path(__file__).resolve().parents[1] / "01_runtime"


class TestOfflineSmoke(unittest.TestCase):
    def test_clean_cjk_spacing_and_spoken_units(self):
        cleaned = clean_cjk_spacing("你 好 ， 世 界 ！ 123 ABC")
        self.assertEqual(cleaned, "你好，世界！123 ABC")
        self.assertEqual(count_spoken_units("你好，世界！123 ABC"), 8)
        self.assertGreater(min_expected_duration_sec("这是一句用于校验最小时长的中文测试句子。"), 1.0)

    def test_parse_sentences_and_clause_fallback_split(self):
        sentences = parse_sentences("第一句测试。第二句测试！第三句测试？")
        self.assertEqual(len(sentences), 3)
        clauses = split_clauses_for_fallback("3、微信小程序的分类，都有哪些，都要如何做？")
        self.assertGreaterEqual(len(clauses), 2)

    def test_read_text_file_txt_and_srt(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            txt = base / "demo.txt"
            txt.write_text("第一行\n第二行", encoding="utf-8")
            self.assertEqual(read_text_file(txt).splitlines(), ["第一行", "第二行"])

            srt = base / "demo.srt"
            srt.write_text(
                "1\n00:00:01,000 --> 00:00:03,000\n字幕第一句\n\n2\n00:00:03,500 --> 00:00:05,000\n字幕第二句\n",
                encoding="utf-8",
            )
            self.assertEqual(read_text_file(srt), "字幕第一句\n字幕第二句")

    def test_cli_validation_rejects_missing_voice_offline(self):
        proc = subprocess.run(
            [sys.executable, "-B", str(RUNTIME_DIR / "indextts" / "cli.py"), "hello", "-v", "nonexistent_voice.wav"],
            cwd=str(RUNTIME_DIR),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=15,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("does not exist", proc.stdout + proc.stderr)


if __name__ == "__main__":
    unittest.main()
