import inspect
import math
import struct
import tempfile
import unittest
import wave
from pathlib import Path

from indextts.app_services.synthesis_service import (
    concat_wav_files,
    count_spoken_units,
    parse_sentences,
)
from indextts.gpt.model import UnifiedVoice
from indextts.infer import IndexTTS


def _write_sine_wav(path: Path, amp: int, duration_sec: float = 0.5, sr: int = 24000) -> Path:
    n = int(duration_sec * sr)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        data = bytearray()
        for i in range(n):
            v = int(amp * math.sin(2 * math.pi * 300.0 * i / sr))
            data.extend(struct.pack("<h", max(-32767, min(32767, v))))
        wf.writeframes(bytes(data))
    return path


def _rms_wav(path: Path) -> float:
    with wave.open(str(path), "rb") as wf:
        raw = wf.readframes(wf.getnframes())
    samples = struct.unpack(f"<{len(raw)//2}h", raw)
    return math.sqrt(sum(s * s for s in samples) / max(1, len(samples)))


class TestF09ProsodyAndSpeed(unittest.TestCase):
    def test_long_sentences_split_into_prosody_friendly_chunks(self):
        long_story = (
            "小白兔正在回家的路上，一只小熊跑了出来向它表白：“小白兔，我喜欢你很久了，来我家做客好吗，我给你吃小熊软糖。”"
            "09小兔子很爱玩，每天都会玩到很晚才回家，直到后来她遇到了小熊，她爱玩的性子收敛了很多，"
            "每天都会窝在家里，等小熊给她做自己最喜欢的胡萝卜汤，每天晚上，小熊都会给她讲一个甜甜的睡前小故事。"
        )
        sents = parse_sentences(long_story)
        self.assertGreaterEqual(len(sents), 4)
        for s in sents:
            units = count_spoken_units(s)
            self.assertGreater(units, 0)
            self.assertLessEqual(units, 42, f"Sentence still too long ({units} units), causes rush: {s}")

    def test_batch_inference_keeps_parallel_fast_path_with_left_padding_and_tight_bucketing(self):
        src_model = inspect.getsource(UnifiedVoice.inference_speech_batch)
        src_infer = inspect.getsource(IndexTTS.infer_batch)
        # Ensure Left-Padding alignment (effective tokens right-aligned next to start_mel_token)
        self.assertIn("left_pad", src_model.lower())
        # Ensure tight length bucketing so short and long sentences are not padded together wildly
        self.assertIn("max_len_diff", src_infer)

    def test_concat_wav_smooths_loudness_jump_between_segments(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            quiet = _write_sine_wav(root / "q.wav", amp=2500)
            loud = _write_sine_wav(root / "l.wav", amp=18000)
            out = root / "merged.wav"
            concat_wav_files([quiet, loud], out, pause_ms=100, normalize_loudness=True)
            self.assertTrue(out.exists())
            # Compare first half vs second half RMS ratio -> should be much closer than original 7.2x jump
            with wave.open(str(out), "rb") as wf:
                raw = wf.readframes(wf.getnframes())
            samples = struct.unpack(f"<{len(raw)//2}h", raw)
            mid = len(samples) // 2
            rms1 = math.sqrt(sum(s * s for s in samples[:mid]) / max(1, mid))
            rms2 = math.sqrt(sum(s * s for s in samples[mid:]) / max(1, len(samples) - mid))
            ratio = max(rms1, rms2) / max(1.0, min(rms1, rms2))
            self.assertLess(ratio, 2.0, f"Loudness jump too abrupt after normalization: ratio={ratio:.2f}")


if __name__ == "__main__":
    unittest.main()
