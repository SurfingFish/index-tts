import json
import re
import shutil
import time
import wave
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable, List, Optional

from indextts.app_services.config_manager import ConfigManager, PROJECT_ROOT
from indextts.app_services.voice_library import VoiceLibraryManager, _safe_filename_stem


@dataclass
class SynthesisResult:
    task_id: str
    voice_name: str
    final_audio_path: Path
    saved_input_path: Path
    intermediate_dir: Path
    intermediate_files: List[Path]
    sentences: List[str]
    elapsed_sec: float


def read_text_file(file_path: str | Path) -> str:
    """Parse text from .txt, .md, .srt, .csv, .json, or .docx files."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"找不到文本文件：{path}")

    ext = path.suffix.lower()
    if ext == ".docx":
        return _read_docx_text(path)

    raw_bytes = path.read_bytes()
    text = None
    for encoding in ("utf-8-sig", "utf-8", "gb18030", "gbk", "utf-16"):
        try:
            text = raw_bytes.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    if text is None:
        text = raw_bytes.decode("utf-8", errors="replace")

    if ext == ".srt":
        lines = []
        for line in text.splitlines():
            s = line.strip()
            if not s or s.isdigit() or "-->" in s:
                continue
            lines.append(s)
        return "\n".join(lines)

    return text.strip()


def _read_docx_text(path: Path) -> str:
    with zipfile.ZipFile(path, "r") as zf:
        xml_bytes = zf.read("word/document.xml")
    root = ET.fromstring(xml_bytes)
    paragraphs: List[str] = []
    for para in root.iter():
        if para.tag.endswith("}p"):
            texts = [node.text for node in para.iter() if node.tag.endswith("}t") and node.text]
            joined = "".join(texts).strip()
            if joined:
                paragraphs.append(joined)
    return "\n".join(paragraphs)


def clean_cjk_spacing(text: str) -> str:
    """Remove redundant spaces between CJK characters and Chinese punctuation that can trigger premature EOS."""
    s = re.sub(r"[\t\r]+", " ", text)
    # Remove spaces adjacent to Chinese punctuation
    s = re.sub(r"\s*([，。！？；：、])\s*", r"\1", s)
    # Remove spaces directly between CJK characters
    s = re.sub(r"(?<=[\u4e00-\u9fff])\s+(?=[\u4e00-\u9fff])", "", s)
    # Collapse remaining repeated spaces
    s = re.sub(r" {2,}", " ", s)
    return s.strip()


def count_spoken_units(text: str) -> int:
    """Estimate speakable units (CJK chars + English words + digits)."""
    cjk = len(re.findall(r"[\u4e00-\u9fff]", text))
    words = len(re.findall(r"[A-Za-z]+", text))
    digits = len(re.findall(r"\d", text))
    return cjk + words + digits


def min_expected_duration_sec(text: str) -> float:
    """Minimum physically plausible speech duration for a sentence to detect premature GPT truncation."""
    units = count_spoken_units(text)
    if units <= 2:
        return 0.35
    if units <= 6:
        return max(0.7, units * 0.16)
    return max(1.2, units * 0.195)


def get_wav_duration_sec(wav_path: Path) -> float:
    try:
        with wave.open(str(wav_path), "rb") as wf:
            rate = wf.getframerate()
            return round(wf.getnframes() / float(rate), 2) if rate > 0 else 0.0
    except Exception:
        return 0.0


def split_clauses_for_fallback(sentence: str) -> List[str]:
    """Split a long multi-comma sentence into smaller clauses when whole-sentence synthesis truncates."""
    parts = [p.strip() for p in re.split(r"(?<=[，,；;：:])\s*", sentence) if p.strip()]
    if len(parts) <= 1:
        return [sentence]
    # Merge tiny leading prefixes like "3、" or "一，" with the following clause
    merged: List[str] = []
    for p in parts:
        if merged and count_spoken_units(merged[-1]) <= 2:
            merged[-1] = merged[-1] + p
        else:
            merged.append(p)
    if len(merged) >= 2 and count_spoken_units(merged[-1]) <= 2:
        merged[-2] = merged[-2] + merged[-1]
        merged.pop()
    return merged if len(merged) > 1 else [sentence]


_STRONG_SENTENCE_ENDINGS = set("。！？；!?;")
_CLOSING_WRAPPERS = set("”’）》】」』\"')]")


def _split_line_sentences(line: str) -> List[str]:
    """Split a single cleaned line into sentences while protecting decimals and keeping closing quotes attached."""
    n = len(line)
    parts: List[str] = []
    start = 0
    i = 0

    while i < n:
        ch = line[i]
        is_boundary = False
        j = i + 1

        if ch in _STRONG_SENTENCE_ENDINGS:
            if ch == "!" and i + 1 < n and line[i + 1] == "=":
                i += 1
                continue
            # Consume consecutive strong sentence-ending punctuation (e.g. ？！, ！！)
            while j < n and line[j] in _STRONG_SENTENCE_ENDINGS:
                j += 1
            # Keep closing quotes/brackets attached to the ending sentence
            while j < n and line[j] in _CLOSING_WRAPPERS:
                j += 1
            is_boundary = True
        elif ch == ".":
            prev_ch = line[i - 1] if i > 0 else ""
            next_ch = line[i + 1] if i + 1 < n else ""
            # Never split inside decimals (1.5, 3.14), numbered prefixes (1. ), or ellipses (...)
            if (
                prev_ch != "."
                and next_ch != "."
                and not prev_ch.isdigit()
                and not next_ch.isdigit()
            ):
                while j < n and line[j] in _CLOSING_WRAPPERS:
                    j += 1
                if j == n or line[j].isspace():
                    is_boundary = True

        if is_boundary:
            seg = line[start:j].strip()
            if seg:
                parts.append(seg)
            while j < n and line[j].isspace():
                j += 1
            start = j
            i = j
        else:
            i += 1

    tail = line[start:].strip()
    if tail:
        parts.append(tail)
    return parts


def parse_sentences(text: str) -> List[str]:
    """Clean and split input text into speakable sentences."""
    if not text or not text.strip():
        return []
    sentences: List[str] = []
    for line in text.splitlines():
        line = clean_cjk_spacing(line)
        if not line:
            continue
        for p in _split_line_sentences(line):
            p = clean_cjk_spacing(p)
            if p and count_spoken_units(p) > 0:
                sentences.append(p)
    return sentences


def concat_wav_files(wav_paths: List[Path], output_path: Path, pause_ms: int = 120) -> Path:
    """Concatenate mono/stereo PCM WAV files of identical sample format with a short pause."""
    if not wav_paths:
        raise ValueError("没有可拼接的中间音频文件")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(wav_paths[0]), "rb") as first:
        params = first.getparams()
        nchannels, sampwidth, framerate = params.nchannels, params.sampwidth, params.framerate

    silence_frames = int(framerate * (pause_ms / 1000.0)) * nchannels * sampwidth
    silence_bytes = b"\x00" * silence_frames

    with wave.open(str(output_path), "wb") as out_wf:
        out_wf.setnchannels(nchannels)
        out_wf.setsampwidth(sampwidth)
        out_wf.setframerate(framerate)
        for idx, wp in enumerate(wav_paths):
            with wave.open(str(wp), "rb") as in_wf:
                out_wf.writeframes(in_wf.readframes(in_wf.getnframes()))
            if idx < len(wav_paths) - 1 and silence_bytes:
                out_wf.writeframes(silence_bytes)
    return output_path


class SynthesisService:
    """End-to-end text parsing, intermediate segment saving, and TTS synthesis."""

    def __init__(
        self,
        config_manager: ConfigManager,
        voice_library: VoiceLibraryManager,
        tts_engine=None,
    ):
        self.config_manager = config_manager
        self.voice_library = voice_library
        self._tts = tts_engine

    def get_engine(self):
        if self._tts is None:
            from indextts.infer import IndexTTS

            ckpt_dir = PROJECT_ROOT / "checkpoints"
            self._tts = IndexTTS(
                model_dir=str(ckpt_dir),
                cfg_path=str(ckpt_dir / "config.yaml"),
            )
        return self._tts

    def synthesize(
        self,
        voice_id: str,
        text: str,
        uploaded_text_file: Optional[str] = None,
        task_label: str = "",
        fast_mode: bool = True,
        progress_cb: Optional[Callable[[float, str], None]] = None,
    ) -> SynthesisResult:
        if not voice_id:
            raise ValueError("请先在音色列表中选择一个已保存的参考音色")

        voice = self.voice_library.get_voice(voice_id)
        ref_audio_path = self.voice_library.get_voice_audio_path(voice_id)
        if not voice or not ref_audio_path:
            raise ValueError("所选音色不存在或音频文件已丢失，请刷新音色列表")

        effective_text = (text or "").strip()
        if not effective_text and uploaded_text_file:
            effective_text = read_text_file(uploaded_text_file)

        sentences = parse_sentences(effective_text)
        if not sentences:
            raise ValueError("请输入目标文本或上传包含有效文字的文件")

        paths = self.config_manager.ensure_directories()
        input_dir = paths["input_dir"]
        output_dir = paths["output_dir"]
        intermediate_root = paths["intermediate_dir"]

        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        suffix = f"_{_safe_filename_stem(task_label)}" if task_label.strip() else ""
        task_id = f"tts_{ts}{suffix}"

        # 1. Save input text & copy uploaded file (if any) into configured input_dir
        saved_input_path = input_dir / f"{task_id}_input.txt"
        saved_input_path.write_text(effective_text, encoding="utf-8")
        if uploaded_text_file and Path(uploaded_text_file).exists():
            src_up = Path(uploaded_text_file)
            shutil.copy2(src_up, input_dir / f"{task_id}_upload{src_up.suffix}")

        # 2. Synthesize sentence-by-sentence into configured intermediate_dir
        task_inter_dir = intermediate_root / task_id
        task_inter_dir.mkdir(parents=True, exist_ok=True)

        engine = self.get_engine()
        t0 = time.time()
        intermediate_files: List[Path] = []
        segment_reports = []
        total = len(sentences)
        seg_paths = [task_inter_dir / f"seg_{idx:03d}.wav" for idx in range(1, total + 1)]

        if fast_mode and total > 1 and hasattr(engine, "infer_batch"):
            if progress_cb:
                progress_cb(0.1, f"正在 GPU 批量并行合成共 {total} 句...")
            engine.infer_batch(str(ref_audio_path), sentences, [str(p) for p in seg_paths], batch_size=5)
            # Run completeness guard on every batched output; only retry/split any truncated segment
            for idx, (sent, seg_path) in enumerate(zip(sentences, seg_paths), start=1):
                if progress_cb:
                    progress_cb(0.75 + 0.2 * (idx / total), f"正在校检第 {idx}/{total} 句完整度...")
                seg_info = self._verify_or_recover_segment(
                    engine, str(ref_audio_path), sent, seg_path, task_inter_dir, idx, fast_mode=fast_mode
                )
                intermediate_files.append(seg_path)
                segment_reports.append(seg_info)
        else:
            for idx, (sent, seg_path) in enumerate(zip(sentences, seg_paths), start=1):
                if progress_cb:
                    progress_cb((idx - 1) / total, f"正在合成第 {idx}/{total} 句：{sent[:24]}...")
                seg_info = self._synthesize_segment_complete(
                    engine, str(ref_audio_path), sent, seg_path, task_inter_dir, idx, fast_mode=fast_mode
                )
                if not seg_path.exists():
                    raise RuntimeError(f"第 {idx} 句音频生成失败：{seg_path}")
                intermediate_files.append(seg_path)
                segment_reports.append(seg_info)

        if progress_cb:
            progress_cb(0.95, "正在拼接最终音频...")

        # 3. Concatenate intermediate segments into final output audio in configured output_dir
        voice_tag = _safe_filename_stem(voice.name)
        final_audio_path = output_dir / f"{task_id}_{voice_tag}.wav"
        concat_wav_files(intermediate_files, final_audio_path)

        elapsed = round(time.time() - t0, 2)

        # Save task metadata alongside intermediate files for traceability
        meta = {
            "task_id": task_id,
            "voice_id": voice.id,
            "voice_name": voice.name,
            "ref_audio_path": str(ref_audio_path),
            "saved_input_path": str(saved_input_path),
            "intermediate_dir": str(task_inter_dir),
            "intermediate_files": [str(p) for p in intermediate_files],
            "final_audio_path": str(final_audio_path),
            "sentence_count": len(sentences),
            "sentences": sentences,
            "segment_reports": segment_reports,
            "elapsed_sec": elapsed,
            "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }
        (task_inter_dir / "task_meta.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        if progress_cb:
            progress_cb(1.0, "语音生成完成")

        return SynthesisResult(
            task_id=task_id,
            voice_name=voice.name,
            final_audio_path=final_audio_path,
            saved_input_path=saved_input_path,
            intermediate_dir=task_inter_dir,
            intermediate_files=intermediate_files,
            sentences=sentences,
            elapsed_sec=elapsed,
        )

    def _invoke_engine(self, engine, ref_audio_path: str, text: str, output_path: str, fast_mode: bool):
        if fast_mode and hasattr(engine, "infer_fast"):
            return engine.infer_fast(ref_audio_path, text, output_path)
        return engine.infer(ref_audio_path, text, output_path)

    def _synthesize_segment_complete(
        self,
        engine,
        ref_audio_path: str,
        sentence: str,
        seg_path: Path,
        work_dir: Path,
        idx: int,
        fast_mode: bool = True,
    ) -> dict:
        """Synthesize one sentence and guard against premature GPT truncation via retry + clause-split fallback."""
        self._invoke_engine(engine, ref_audio_path, sentence, str(seg_path), fast_mode=fast_mode)
        return self._verify_or_recover_segment(
            engine, ref_audio_path, sentence, seg_path, work_dir, idx, fast_mode=fast_mode
        )

    def _verify_or_recover_segment(
        self,
        engine,
        ref_audio_path: str,
        sentence: str,
        seg_path: Path,
        work_dir: Path,
        idx: int,
        fast_mode: bool = True,
    ) -> dict:
        """Verify an already-generated segment WAV is complete; retry or clause-split only if truncated."""
        min_dur = min_expected_duration_sec(sentence)
        units = count_spoken_units(sentence)
        retries = 0
        fallback_split = False

        if not seg_path.exists():
            self._invoke_engine(engine, ref_audio_path, sentence, str(seg_path), fast_mode=fast_mode)
        best_dur = get_wav_duration_sec(seg_path)

        # If audio is suspiciously short (premature EOS), retry up to 2 times keeping the best candidate
        if best_dur < min_dur:
            best_backup = work_dir / f".seg_{idx:03d}_best.wav"
            shutil.copy2(seg_path, best_backup)
            for attempt in range(2):
                retries += 1
                cand = work_dir / f".seg_{idx:03d}_retry_{attempt + 1}.wav"
                self._invoke_engine(engine, ref_audio_path, sentence, str(cand), fast_mode=fast_mode)
                cand_dur = get_wav_duration_sec(cand)
                if cand_dur > best_dur:
                    best_dur = cand_dur
                    shutil.copy2(cand, best_backup)
                try:
                    cand.unlink(missing_ok=True)
                except OSError:
                    pass
                if best_dur >= min_dur:
                    break
            shutil.move(str(best_backup), str(seg_path))

        # Final fallback: if still truncated and sentence has multiple comma clauses, split and synthesize each clause
        if best_dur < min_dur:
            clauses = split_clauses_for_fallback(sentence)
            if len(clauses) > 1:
                fallback_split = True
                clause_wavs: List[Path] = []
                for c_idx, clause in enumerate(clauses, start=1):
                    c_path = work_dir / f".seg_{idx:03d}_clause_{c_idx}.wav"
                    self._invoke_engine(engine, ref_audio_path, clause, str(c_path), fast_mode=fast_mode)
                    clause_wavs.append(c_path)
                concat_wav_files(clause_wavs, seg_path, pause_ms=90)
                best_dur = get_wav_duration_sec(seg_path)
                for cp in clause_wavs:
                    try:
                        cp.unlink(missing_ok=True)
                    except OSError:
                        pass

        return {
            "index": idx,
            "text": sentence,
            "spoken_units": units,
            "min_expected_sec": round(min_dur, 2),
            "actual_duration_sec": best_dur,
            "retries": retries,
            "fallback_split": fallback_split,
        }

    def list_recent_outputs(self, limit: int = 20) -> List[List[str]]:
        output_dir = self.config_manager.get_resolved_paths()["output_dir"]
        if not output_dir.exists():
            return []
        wavs = sorted(
            [p for p in output_dir.glob("*.wav") if p.is_file()],
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )[:limit]
        rows: List[List[str]] = []
        for p in wavs:
            size_kb = p.stat().st_size / 1024.0
            mtime = datetime.fromtimestamp(p.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")
            rows.append([p.name, f"{size_kb:.1f} KB", mtime, str(p)])
        return rows
