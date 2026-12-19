import json
import os
import re
import shutil
import subprocess
import tempfile
import uuid
import wave
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from indextts.app_services.config_manager import ConfigManager, PROJECT_ROOT


SUPPORTED_AUDIO_EXTS = {".wav", ".mp3", ".flac", ".m4a", ".ogg", ".aac", ".wma"}
SUPPORTED_VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".flv", ".ts", ".m4v"}
SUPPORTED_MEDIA_EXTS = SUPPORTED_AUDIO_EXTS | SUPPORTED_VIDEO_EXTS


@dataclass
class VoiceProfile:
    id: str
    name: str
    filename: str
    description: str
    source_filename: str
    duration_sec: float
    created_at: str


def _find_ffmpeg() -> Optional[str]:
    bundled = PROJECT_ROOT / "ffmpeg" / "bin" / "ffmpeg.exe"
    if bundled.exists():
        return str(bundled)
    found = shutil.which("ffmpeg")
    return found


def _safe_filename_stem(name: str) -> str:
    cleaned = re.sub(r'[\\/:*?"<>|\s]+', "_", name.strip())
    cleaned = cleaned.strip("._")
    return cleaned[:48] or "voice"


def _probe_wav_duration(wav_path: Path) -> float:
    try:
        with wave.open(str(wav_path), "rb") as wf:
            frames = wf.getnframes()
            rate = wf.getframerate()
            return round(frames / float(rate), 2) if rate > 0 else 0.0
    except Exception:
        return 0.0


class VoiceLibraryManager:
    """Manages persistent reference voice profiles (audio & video extraction)."""

    def __init__(self, config_manager: ConfigManager):
        self.config_manager = config_manager
        self.ffmpeg_path = _find_ffmpeg()

    @property
    def voice_dir(self) -> Path:
        path = self.config_manager.get_resolved_paths()["voice_library_dir"]
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def index_file(self) -> Path:
        return self.voice_dir / "voices.json"

    def _load_index(self) -> List[VoiceProfile]:
        voices: List[VoiceProfile] = []
        if self.index_file.exists():
            try:
                raw = json.loads(self.index_file.read_text(encoding="utf-8"))
                for item in raw:
                    vp = VoiceProfile(
                        id=str(item.get("id", "")),
                        name=str(item.get("name", "")),
                        filename=str(item.get("filename", "")),
                        description=str(item.get("description", "")),
                        source_filename=str(item.get("source_filename", "")),
                        duration_sec=float(item.get("duration_sec", 0.0)),
                        created_at=str(item.get("created_at", "")),
                    )
                    if vp.id and vp.filename and (self.voice_dir / vp.filename).exists():
                        voices.append(vp)
            except Exception:
                voices = []

        # Auto-discover untracked audio files placed directly in voice_dir
        tracked_files = {v.filename for v in voices}
        discovered = False
        for entry in sorted(self.voice_dir.iterdir()):
            if entry.is_file() and entry.suffix.lower() in SUPPORTED_AUDIO_EXTS and entry.name not in tracked_files:
                duration = _probe_wav_duration(entry) if entry.suffix.lower() == ".wav" else 0.0
                vp = VoiceProfile(
                    id=uuid.uuid4().hex[:8],
                    name=entry.stem,
                    filename=entry.name,
                    description="从音色目录自动发现",
                    source_filename=entry.name,
                    duration_sec=duration,
                    created_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                )
                voices.append(vp)
                tracked_files.add(entry.name)
                discovered = True

        if discovered or not self.index_file.exists():
            self._save_index(voices)
        return voices

    def _save_index(self, voices: List[VoiceProfile]) -> None:
        self.voice_dir.mkdir(parents=True, exist_ok=True)
        payload = json.dumps([asdict(v) for v in voices], ensure_ascii=False, indent=2)
        fd, tmp_name = tempfile.mkstemp(dir=str(self.voice_dir), suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(payload)
            os.replace(tmp_name, self.index_file)
        except Exception:
            if os.path.exists(tmp_name):
                os.remove(tmp_name)
            raise

    def _convert_to_wav(self, src: Path, dst: Path) -> None:
        if self.ffmpeg_path:
            cmd = [
                self.ffmpeg_path,
                "-y",
                "-i",
                str(src),
                "-vn",
                "-ac",
                "1",
                "-ar",
                "24000",
                "-sample_fmt",
                "s16",
                str(dst),
            ]
            proc = subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            if proc.returncode == 0 and dst.exists() and dst.stat().st_size > 44:
                return
            raise RuntimeError(f"FFmpeg 音频提取/转码失败: {proc.stderr[-300:]}")

        if src.suffix.lower() == ".wav":
            shutil.copy2(src, dst)
            return
        raise RuntimeError("未找到 FFmpeg，仅支持直接导入 .wav 文件")

    def list_voices(self) -> List[VoiceProfile]:
        return self._load_index()

    def get_voice(self, voice_id: str) -> Optional[VoiceProfile]:
        for v in self._load_index():
            if v.id == voice_id:
                return v
        return None

    def get_voice_audio_path(self, voice_id: str) -> Optional[Path]:
        vp = self.get_voice(voice_id)
        if not vp:
            return None
        path = self.voice_dir / vp.filename
        return path if path.exists() else None

    def get_dropdown_choices(self) -> List[Tuple[str, str]]:
        """Returns Gradio dropdown choices as (label, voice_id)."""
        choices: List[Tuple[str, str]] = []
        for v in self._load_index():
            dur_str = f"{v.duration_sec:.1f}s" if v.duration_sec > 0 else "未知时长"
            desc_part = f" | {v.description}" if v.description else ""
            label = f"{v.name} ({dur_str}){desc_part}"
            choices.append((label, v.id))
        return choices

    def get_table_rows(self) -> List[List[str]]:
        rows: List[List[str]] = []
        for v in self._load_index():
            rows.append([
                v.id,
                v.name,
                f"{v.duration_sec:.1f}s" if v.duration_sec > 0 else "-",
                v.description or "-",
                v.filename,
                v.created_at,
            ])
        return rows

    def add_voice(
        self,
        source_path: str | Path,
        name: str = "",
        description: str = "",
    ) -> Tuple[bool, str, Optional[VoiceProfile]]:
        if not source_path:
            return False, "请先上传参考音频或参考视频文件", None

        src = Path(source_path)
        if not src.exists():
            return False, f"文件不存在：{src}", None

        ext = src.suffix.lower()
        if ext not in SUPPORTED_MEDIA_EXTS:
            return False, f"不支持的文件格式：{ext}（支持常见音频及 MP4/MOV/MKV 等视频）", None

        display_name = name.strip() or src.stem
        voices = self._load_index()

        # Avoid exact duplicate display names by appending suffix if needed
        existing_names = {v.name for v in voices}
        final_name = display_name
        idx = 2
        while final_name in existing_names:
            final_name = f"{display_name}_{idx}"
            idx += 1

        voice_id = uuid.uuid4().hex[:8]
        filename = f"{_safe_filename_stem(final_name)}_{voice_id}.wav"
        dst = self.voice_dir / filename

        try:
            self._convert_to_wav(src, dst)
        except Exception as exc:
            if dst.exists():
                dst.unlink(missing_ok=True)
            return False, f"保存音色失败：{exc}", None

        duration = _probe_wav_duration(dst)
        profile = VoiceProfile(
            id=voice_id,
            name=final_name,
            filename=filename,
            description=description.strip(),
            source_filename=src.name,
            duration_sec=duration,
            created_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        )
        voices.insert(0, profile)
        self._save_index(voices)

        tip = ""
        if duration > 10.0:
            tip = "（提示：音频超过 10 秒，推理时系统将自动截取前 10 秒作为音色特征）"
        return True, f"音色「{final_name}」已保存（{duration:.1f}s）{tip}", profile

    def delete_voice(self, voice_id: str) -> Tuple[bool, str]:
        if not voice_id:
            return False, "请先选择要删除的音色"
        voices = self._load_index()
        target = None
        remaining = []
        for v in voices:
            if v.id == voice_id:
                target = v
            else:
                remaining.append(v)
        if target is None:
            return False, f"未找到音色 ID：{voice_id}"

        audio_path = self.voice_dir / target.filename
        if audio_path.exists():
            audio_path.unlink(missing_ok=True)
        self._save_index(remaining)
        return True, f"已删除音色「{target.name}」"
