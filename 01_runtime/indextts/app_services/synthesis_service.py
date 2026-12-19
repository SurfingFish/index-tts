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


def parse_sentences(text: str) -> List[str]:
    """Clean and split input text into speakable sentences."""
    if not text or not text.strip():
        return []
    sentences: List[str] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = re.split(r"(?<=[。！？；!?.;])\s*", line)
        for p in parts:
            p = p.strip()
            if p:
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
        total = len(sentences)

        for idx, sent in enumerate(sentences, start=1):
            if progress_cb:
                progress_cb((idx - 1) / total, f"正在合成第 {idx}/{total} 句：{sent[:24]}...")
            seg_path = task_inter_dir / f"seg_{idx:03d}.wav"
            engine.infer(str(ref_audio_path), sent, str(seg_path))
            if not seg_path.exists():
                raise RuntimeError(f"第 {idx} 句音频生成失败：{seg_path}")
            intermediate_files.append(seg_path)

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
