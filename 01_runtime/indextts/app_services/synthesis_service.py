import audioop
import json
import math
import re
import shutil
import struct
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
        return 0.30
    if units <= 6:
        return max(0.55, units * 0.135)
    return max(0.95, units * 0.145)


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
_WEAK_CLAUSE_DELIMITERS = set("，,；;：:、")
_OPENING_WRAPPERS = set("“‘（《【「『\"'([")
_CLOSING_WRAPPERS = set("”’）》】」』\"')]")


def _join_clauses(clauses: List[str]) -> str:
    if not clauses:
        return ""
    out = clauses[0]
    for nxt in clauses[1:]:
        if not nxt:
            continue
        if out and out[-1] in ",;:" and nxt[0].isascii() and nxt[0].isalnum():
            out = out + " " + nxt
        else:
            out = out + nxt
    return out


def _split_clauses_preserving_wrappers(sentence: str) -> List[str]:
    """Split a long sentence on weak clause boundaries without breaking numbers or detaching closing quotes."""
    n = len(sentence)
    parts: List[str] = []
    start = 0
    i = 0

    while i < n:
        ch = sentence[i]
        if ch in _WEAK_CLAUSE_DELIMITERS:
            prev_ch = sentence[i - 1] if i > 0 else ""
            next_ch = sentence[i + 1] if i + 1 < n else ""
            # Protect numeric separators like 1,000 or 12:30
            if ch in (",", ":") and prev_ch.isdigit() and next_ch.isdigit():
                i += 1
                continue
            j = i + 1
            while j < n and sentence[j] in _WEAK_CLAUSE_DELIMITERS:
                j += 1
            while j < n and sentence[j] in _CLOSING_WRAPPERS:
                j += 1
            seg = sentence[start:j].strip()
            if seg:
                parts.append(seg)
            while j < n and sentence[j].isspace():
                j += 1
            start = j
            i = j
        else:
            i += 1

    tail = sentence[start:].strip()
    if tail:
        parts.append(tail)

    # Merge any zero-spoken-unit fragments into an adjacent clause
    cleaned: List[str] = []
    for p in parts:
        if count_spoken_units(p) == 0:
            if cleaned:
                cleaned[-1] = cleaned[-1] + p
            else:
                cleaned.append(p)
        elif cleaned and count_spoken_units(cleaned[-1]) == 0:
            cleaned[-1] = cleaned[-1] + p
        else:
            cleaned.append(p)
    return cleaned if cleaned else [sentence]


def _soft_split_long_clause(clause: str, max_spoken_units: int) -> List[str]:
    """Soft-split a punctuation-free oversized clause into balanced chunks without breaking numbers/words/quotes."""
    total = count_spoken_units(clause)
    if total <= max_spoken_units:
        return [clause]

    raw_tokens = re.findall(r"\d+(?:[.,:]\d+)*|[A-Za-z]+|\s+|.", clause)
    atoms: List[str] = []
    pending_prefix = ""
    for tok in raw_tokens:
        if tok in _OPENING_WRAPPERS:
            pending_prefix += tok
        elif tok in _CLOSING_WRAPPERS or (len(tok) == 1 and tok in _WEAK_CLAUSE_DELIMITERS | _STRONG_SENTENCE_ENDINGS):
            if atoms:
                atoms[-1] += pending_prefix + tok
                pending_prefix = ""
            else:
                pending_prefix += tok
        else:
            atoms.append(pending_prefix + tok)
            pending_prefix = ""
    if pending_prefix:
        if atoms:
            atoms[-1] += pending_prefix
        else:
            atoms.append(pending_prefix)

    atom_units = [count_spoken_units(a) for a in atoms]
    num_parts = max(2, math.ceil(total / max_spoken_units))
    target = total / float(num_parts)

    parts: List[str] = []
    cur_atoms: List[str] = []
    cur_u = 0
    rem_u = total

    for atom, au in zip(atoms, atom_units):
        if cur_atoms and cur_u + au > max_spoken_units:
            seg = "".join(cur_atoms).strip()
            if seg:
                parts.append(seg)
            cur_atoms = [atom]
            cur_u = au
            rem_u -= au
            continue

        if (
            cur_atoms
            and cur_u >= target
            and rem_u >= 5
            and abs((cur_u + au) - target) > abs(cur_u - target)
        ):
            seg = "".join(cur_atoms).strip()
            if seg:
                parts.append(seg)
            cur_atoms = [atom]
            cur_u = au
            rem_u -= au
            continue

        cur_atoms.append(atom)
        cur_u += au
        rem_u -= au

    if cur_atoms:
        seg = "".join(cur_atoms).strip()
        if seg:
            parts.append(seg)

    # Avoid leaving an orphan <=4-unit tail if it can merge safely
    if len(parts) >= 2 and count_spoken_units(parts[-1]) <= 4:
        if count_spoken_units(parts[-2]) + count_spoken_units(parts[-1]) <= max_spoken_units:
            parts[-2] = parts[-2] + parts[-1]
            parts.pop()
    return [p for p in parts if p and count_spoken_units(p) > 0] or [clause]


def _split_long_sentence(
    sentence: str,
    max_spoken_units: int = 38,
    min_chunk_units: int = 15,
) -> List[str]:
    """Split an overly long sentence into balanced prosody-friendly chunks (~15..max_spoken_units)."""
    total = count_spoken_units(sentence)
    if total <= max_spoken_units:
        return [sentence]

    raw_clauses = _split_clauses_preserving_wrappers(sentence)
    clauses: List[str] = []
    for c in raw_clauses:
        if count_spoken_units(c) > max_spoken_units:
            clauses.extend(_soft_split_long_clause(c, max_spoken_units))
        else:
            clauses.append(c)

    if len(clauses) <= 1:
        return clauses

    u = [count_spoken_units(c) for c in clauses]
    m = len(clauses)
    prefix = [0] * (m + 1)
    for idx, val in enumerate(u):
        prefix[idx + 1] = prefix[idx] + val

    min_chunks = max(2, math.ceil(prefix[m] / float(max_spoken_units)))
    ideal = min(float(max_spoken_units), max(float(min_chunk_units), prefix[m] / float(min_chunks)))
    slack = 4 if max_spoken_units >= 30 else 0

    dp = [float("inf")] * (m + 1)
    prev = [-1] * (m + 1)
    dp[0] = 0.0

    for j in range(1, m + 1):
        for i in range(j - 1, -1, -1):
            seg_u = prefix[j] - prefix[i]
            if seg_u > max_spoken_units + slack:
                break
            cost = (seg_u - ideal) ** 2 + 15.0
            if seg_u > max_spoken_units:
                cost += 2000.0 + (seg_u - max_spoken_units) * 200.0
            if seg_u <= 4:
                cost += 10000.0 + (5 - seg_u) * 1000.0
            elif seg_u < min_chunk_units:
                cost += ((min_chunk_units - seg_u) ** 2) * 8.0

            seg_text = _join_clauses(clauses[i:j])
            if (
                seg_text.count("“") == seg_text.count("”")
                and seg_text.count("（") == seg_text.count("）")
            ):
                cost -= 6.0
            if clauses[j - 1] and clauses[j - 1][-1] in "：；:;":
                cost -= 6.0

            cand = dp[i] + cost
            if cand < dp[j]:
                dp[j] = cand
                prev[j] = i

    if prev[m] == -1:
        return clauses

    chunks: List[str] = []
    cur = m
    while cur > 0:
        p_idx = prev[cur]
        seg = _join_clauses(clauses[p_idx:cur]).strip()
        if seg:
            chunks.append(seg)
        cur = p_idx
    chunks.reverse()
    return chunks if chunks else [sentence]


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


def parse_sentences(text: str, max_spoken_units: int = 38) -> List[str]:
    """Clean and split input text into prosody-friendly speakable sentences."""
    if not text or not text.strip():
        return []
    sentences: List[str] = []
    for line in text.splitlines():
        line = clean_cjk_spacing(line)
        if not line:
            continue
        for p in _split_line_sentences(line):
            p = clean_cjk_spacing(p)
            if not p or count_spoken_units(p) == 0:
                continue
            if max_spoken_units and count_spoken_units(p) > max_spoken_units:
                for chunk in _split_long_sentence(p, max_spoken_units=max_spoken_units):
                    chunk = clean_cjk_spacing(chunk)
                    if chunk and count_spoken_units(chunk) > 0:
                        sentences.append(chunk)
            else:
                sentences.append(p)
    return sentences


def _apply_linear_fade_pcm16(raw: bytes, nchannels: int, framerate: int, fade_ms: int) -> bytes:
    """Apply short linear fade-in and fade-out to 16-bit signed PCM frames to avoid boundary clicks."""
    if fade_ms <= 0 or not raw:
        return raw
    frame_bytes = nchannels * 2
    n_frames = len(raw) // frame_bytes
    fade_frames = min(int(framerate * (fade_ms / 1000.0)), n_frames // 2)
    if fade_frames <= 0:
        return raw

    buf = bytearray(raw)
    for i in range(fade_frames):
        factor = i / float(fade_frames)
        # Fade-in at start
        start_base = i * frame_bytes
        # Fade-out at end
        end_base = (n_frames - 1 - i) * frame_bytes
        for ch in range(nchannels):
            s_off = start_base + ch * 2
            s_val = struct.unpack_from("<h", buf, s_off)[0]
            struct.pack_into("<h", buf, s_off, max(-32767, min(32767, int(round(s_val * factor)))))

            e_off = end_base + ch * 2
            e_val = struct.unpack_from("<h", buf, e_off)[0]
            struct.pack_into("<h", buf, e_off, max(-32767, min(32767, int(round(e_val * factor)))))
    return bytes(buf)


def concat_wav_files(
    wav_paths: List[Path],
    output_path: Path,
    pause_ms: int = 120,
    normalize_loudness: bool = True,
    fade_ms: int = 8,
) -> Path:
    """Concatenate mono/stereo PCM WAV files with gentle RMS loudness alignment and short edge fades."""
    if not wav_paths:
        raise ValueError("没有可拼接的中间音频文件")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(wav_paths[0]), "rb") as first:
        params = first.getparams()
        nchannels, sampwidth, framerate = params.nchannels, params.sampwidth, params.framerate

    segments: List[bytes] = []
    for wp in wav_paths:
        with wave.open(str(wp), "rb") as in_wf:
            segments.append(in_wf.readframes(in_wf.getnframes()))

    if normalize_loudness and sampwidth == 2 and len(segments) >= 2:
        seg_rms = [audioop.rms(seg, sampwidth) if seg else 0 for seg in segments]
        non_silent = sorted(r for r in seg_rms if r >= 50)
        if len(non_silent) >= 2:
            mid = len(non_silent) // 2
            if len(non_silent) % 2 == 1:
                target_rms = float(non_silent[mid])
            else:
                # Geometric median (exact midpoint in dB loudness space)
                target_rms = math.sqrt(float(non_silent[mid - 1]) * float(non_silent[mid]))

            normalized: List[bytes] = []
            for seg, rms in zip(segments, seg_rms):
                if not seg or rms < 50:
                    normalized.append(seg)
                    continue
                gain = target_rms / float(rms)
                gain = max(0.45, min(2.2, gain))
                peak = audioop.max(seg, sampwidth)
                if peak > 0 and peak * gain > 30000.0:
                    gain = min(gain, 30000.0 / float(peak))
                if abs(gain - 1.0) > 1e-3:
                    seg = audioop.mul(seg, sampwidth, gain)
                normalized.append(seg)
            segments = normalized

    if fade_ms > 0 and sampwidth == 2:
        segments = [_apply_linear_fade_pcm16(seg, nchannels, framerate, fade_ms) for seg in segments]

    silence_frames = int(framerate * (pause_ms / 1000.0)) * nchannels * sampwidth if pause_ms > 0 else 0
    silence_bytes = b"\x00" * silence_frames

    with wave.open(str(output_path), "wb") as out_wf:
        out_wf.setnchannels(nchannels)
        out_wf.setsampwidth(sampwidth)
        out_wf.setframerate(framerate)
        for idx, seg in enumerate(segments):
            if seg:
                out_wf.writeframes(seg)
            if idx < len(segments) - 1 and silence_bytes:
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
        ref_audio_override: Optional[str | Path] = None,
    ) -> SynthesisResult:
        if not voice_id:
            raise ValueError("请先在音色列表中选择一个已保存的参考音色")

        voice = self.voice_library.get_voice(voice_id)
        ref_audio_path = self.voice_library.get_voice_audio_path(voice_id)
        if not voice or not ref_audio_path:
            raise ValueError("所选音色不存在或音频文件已丢失，请刷新音色列表")
        if ref_audio_override is not None:
            override_p = Path(ref_audio_override).expanduser().resolve()
            if not override_p.exists() or not override_p.is_file():
                raise ValueError(f"指定的参考音频覆盖文件不存在：{override_p}")
            ref_audio_path = override_p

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
