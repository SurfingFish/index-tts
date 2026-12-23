import unittest

from indextts.app_services.synthesis_service import count_spoken_units, parse_sentences
from indextts.utils.chinese_text_cleaner import preprocess_chinese_speech_text
from indextts.utils.front import TextNormalizer


class TestF06ChineseTextNorm(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tn = TextNormalizer()
        cls.tn.load()

    def test_decimal_never_split_and_reads_dian(self):
        line = "解剖学基础 + 手法（技术） = 1.5万月薪，不要无效努力。圆周率约3.1415。"
        sents = parse_sentences(line)
        self.assertTrue(any("1.5万" in s for s in sents), f"1.5万 was split unexpectedly: {sents}")
        self.assertTrue(any("3.1415" in s for s in sents), f"3.1415 was split unexpectedly: {sents}")

        norm1 = self.tn.infer("解剖学基础 + 手法（技术） = 1.5万月薪，不要无效努力。")
        self.assertIn("一点五万", norm1)
        self.assertIn("加", norm1)
        self.assertIn("等于", norm1)
        self.assertNotIn("(", norm1)
        self.assertNotIn("（", norm1)
        self.assertNotIn("'", norm1)

    def test_dashes_ellipsis_ranges_and_punctuation_for_chinese(self):
        # Em-dash must NOT become "减减"
        norm_dash = self.tn.infer("肩痛的话你捏前面这个位置——胳肢窝下来一点的位置（超级痛）")
        self.assertNotIn("减", norm_dash)
        self.assertNotIn("—", norm_dash)
        self.assertNotIn("'", norm_dash)

        # Numeric range should read "到"
        norm_range = self.tn.infer("建议休息5—7天，大概3~5次即可。")
        self.assertIn("五到七天", norm_range)
        self.assertIn("三到五次", norm_range)
        self.assertNotIn("减", norm_range)

        # Negative number still reads 负
        norm_neg = self.tn.infer("零下温度大约-5℃，湿度60%。")
        self.assertIn("负五", norm_neg)
        self.assertIn("摄氏度", norm_neg)
        self.assertIn("百分之六十", norm_neg)

        # Ellipsis & quotes & book titles & markdown stripped cleanly
        cleaned = preprocess_chinese_speech_text("### **第一章**《小故事》：你好……“世界”！`code` >= 10 × 2")
        self.assertNotIn("#", cleaned)
        self.assertNotIn("*", cleaned)
        self.assertNotIn("《", cleaned)
        self.assertNotIn("》", cleaned)
        self.assertNotIn("`", cleaned)
        self.assertIn("大于等于", cleaned)
        self.assertIn("乘以", cleaned)

    def test_no_orphan_closing_quotes_in_story_sentences(self):
        story = (
            '小白兔说：“我喜欢你很久了，吃小熊软糖。”小白兔跑走了。\n'
            '小熊说：“这会儿就只有小熊硬糖了。”\n'
            '她叫：窝挨你（我爱你）。'
        )
        sents = parse_sentences(story)
        self.assertGreaterEqual(len(sents), 3)
        for s in sents:
            self.assertGreater(count_spoken_units(s), 0, f"Orphan punctuation sentence found: {s!r}")
            self.assertFalse(s.startswith("”"), f"Leading stray closing quote: {s!r}")

    def test_preserve_pinyin_tone_override(self):
        norm = self.tn.infer("晕 XUAN4 是 一 种 GAN3 觉")
        self.assertIn("xvan4", norm)
        self.assertIn("gan3", norm)


if __name__ == "__main__":
    unittest.main()
