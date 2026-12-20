import audioop
import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
import uuid
import wave
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from indextts.app_services.config_manager import ConfigManager, PROJECT_ROOT


SUPPORTED_AUDIO_EXTS = {
    ".wav", ".mp3", ".flac", ".m4a", ".aac", ".ogg", ".opus", ".wma", ".amr",
}
SUPPORTED_VIDEO_EXTS = {
    ".mp4", ".mov", ".mkv", ".avi", ".webm", ".flv", ".m4v", ".ts",
}
SUPPORTED_MEDIA_EXTS = SUPPORTED_AUDIO_EXTS | SUPPORTED_VIDEO_EXTS

SUPPORTED_AUDIO_LABEL = "WAV / MP3 / FLAC / M4A / AAC / OGG / OPUS / WMA / AMR"
SUPPORTED_VIDEO_LABEL = "MP4 / MOV / MKV / AVI / WEBM / FLV / M4V / TS"

MAX_UPLOAD_SIZE_MB = 200
MIN_AUDIO_DURATION_SEC = 1.0
SILENCE_RMS_THRESHOLD = 40  # 16-bit PCM RMS threshold (0..32767)


@dataclass
class VoiceProfile:
    id: str
    name: str
    filename: str
    description: str
    source_filename: str
    duration_sec: float
    created_at: str


@dataclass
class VoiceUploadResult:
    ok: bool
    error_code: str
    title: str
    reason: str
    suggestions: List[str] = field(default_factory=list)
    profile: Optional[VoiceProfile] = None
    detail: str = ""

    @property
    def summary_message(self) -> str:
        if self.ok:
            return f"{self.title}：{self.reason}" if self.reason else self.title
        return f"{self.title}：{self.reason}"


def _find_ffmpeg() -> Optional[str]:
    bundled = PROJECT_ROOT / "ffmpeg" / "bin" / "ffmpeg.exe"
    if bundled.exists():
        return str(bundled)
    return shutil.which("ffmpeg")


def _safe_filename_stem(name: str) -> str:
    cleaned = re.sub(r'[\\/:*?"<>|\s]+', "_", name.strip())
    cleaned = cleaned.strip("._")
    return cleaned[:48] or "voice"


def _probe_wav_metrics(wav_path: Path) -> Tuple[float, int]:
    """Return (duration_sec, rms_amplitude) for a 16-bit PCM WAV file."""
    try:
        with wave.open(str(wav_path), "rb") as wf:
            frames = wf.getnframes()
            rate = wf.getframerate()
            sampwidth = wf.getsampwidth()
            duration = round(frames / float(rate), 2) if rate > 0 else 0.0
            if frames <= 0 or rate <= 0:
                return 0.0, 0
            # Inspect up to first 15 seconds for RMS check
            sample_frames = min(frames, int(rate * 15))
            raw = wf.readframes(sample_frames)
            rms = audioop.rms(raw, sampwidth) if raw else 0
            return duration, rms
    except Exception:
        return 0.0, 0


def _probe_wav_duration(wav_path: Path) -> float:
    dur, _ = _probe_wav_metrics(wav_path)
    return dur


class VoiceLibraryManager:
    """Manages persistent reference voice profiles with robust validation & diagnostics."""

    def __init__(self, config_manager: ConfigManager):
        self.config_manager = config_manager
        self.ffmpeg_path = _find_ffmpeg()
        self._lock = threading.RLock()

    @property
    def voice_dir(self) -> Path:
        path = self.config_manager.get_resolved_paths()["voice_library_dir"]
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def index_file(self) -> Path:
        return self.voice_dir / "voices.json"

    def _load_index(self) -> List[VoiceProfile]:
        with self._lock:
            voices: List[VoiceProfile] = []
            if self.index_file.exists():
                try:
                    raw = json.loads(self.index_file.read_text(encoding="utf-8"))
                    for item in raw:
                        filename = str(item.get("filename", ""))
                        if not filename or Path(filename).name != filename:
                            continue
                        vp = VoiceProfile(
                            id=str(item.get("id", "")),
                            name=str(item.get("name", "")),
                            filename=filename,
                            description=str(item.get("description", "")),
                            source_filename=str(item.get("source_filename", "")),
                            duration_sec=float(item.get("duration_sec", 0.0)),
                            created_at=str(item.get("created_at", "")),
                        )
                        if vp.id and (self.voice_dir / vp.filename).exists():
                            voices.append(vp)
                except Exception:
                    voices = []

            # Auto-discover untracked audio files placed directly in voice_dir
            tracked_files = {v.filename for v in voices}
            discovered = False
            for entry in sorted(self.voice_dir.iterdir()):
                if (
                    entry.is_file()
                    and not entry.name.startswith(".")
                    and entry.suffix.lower() in SUPPORTED_AUDIO_EXTS
                    and entry.name not in tracked_files
                ):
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

    def precheck_upload(self, source_path: str | Path | None) -> VoiceUploadResult:
        """Fast pre-validation before FFmpeg transcoding."""
        if not source_path:
            return VoiceUploadResult(
                ok=False,
                error_code="NO_FILE",
                title="未检测到上传文件",
                reason="您还没有上传任何参考音频或参考视频文件，或文件仍在上传中。",
                suggestions=[
                    "请先点击上传区域选择本地文件，或将文件拖入上传框。",
                    "等待文件上传进度条完成并显示文件名后，再点击「保存到音色库」。",
                    f"支持的音频格式：{SUPPORTED_AUDIO_LABEL}；视频格式：{SUPPORTED_VIDEO_LABEL}。",
                ],
            )

        src = Path(source_path)
        if not src.exists() or not src.is_file():
            return VoiceUploadResult(
                ok=False,
                error_code="FILE_NOT_FOUND",
                title="文件不存在或已被临时清理",
                reason=f"系统无法读取文件路径：{src.name}",
                suggestions=[
                    "请重新上传该文件后再点击保存。",
                    "避免在上传后立即移动或删除本地源文件。",
                ],
            )

        size_bytes = src.stat().st_size
        if size_bytes == 0:
            return VoiceUploadResult(
                ok=False,
                error_code="FILE_EMPTY",
                title="上传的文件为空（0 字节）",
                reason=f"文件「{src.name}」内容为空，不包含任何音频数据。",
                suggestions=[
                    "请先在本地播放器中确认该文件可以正常播放声音。",
                    "重新导出或录制一段 3~10 秒的清晰人声 WAV/MP3 文件后再次上传。",
                ],
            )

        size_mb = size_bytes / (1024 * 1024)
        if size_mb > MAX_UPLOAD_SIZE_MB:
            return VoiceUploadResult(
                ok=False,
                error_code="FILE_TOO_LARGE",
                title=f"文件体积过大（{size_mb:.1f} MB）",
                reason=f"单次上传文件超过上限 {MAX_UPLOAD_SIZE_MB} MB，可能导致浏览器上传中断或转码超时。",
                suggestions=[
                    "音色克隆只需要 3~10 秒人声片段，无需上传整部视频或长录音。",
                    "请使用剪映 / FFmpeg 截取其中 5~10 秒清晰人声导出为 WAV 或 MP3 后上传。",
                ],
            )

        ext = src.suffix.lower()
        if ext not in SUPPORTED_MEDIA_EXTS:
            ext_display = ext if ext else "无扩展名"
            return VoiceUploadResult(
                ok=False,
                error_code="UNSUPPORTED_FORMAT",
                title=f"不支持的文件格式（{ext_display}）",
                reason=f"文件「{src.name}」不是有效的音视频格式，无法提取参考音色。",
                suggestions=[
                    f"请上传符合要求的音频文件：{SUPPORTED_AUDIO_LABEL}。",
                    f"或上传包含人声音轨的视频文件：{SUPPORTED_VIDEO_LABEL}。",
                    "请勿上传文档（.txt/.pdf/.docx）、图片（.jpg/.png）或压缩包（.zip）作为音色参考。",
                ],
            )

        return VoiceUploadResult(
            ok=True,
            error_code="OK",
            title="文件格式预检通过",
            reason=f"已识别文件「{src.name}」（{size_mb:.2f} MB），点击保存即可完成转码与入库。",
        )

    def _convert_to_wav(self, src: Path, dst: Path) -> VoiceUploadResult:
        """Convert any supported audio/video file to 24kHz mono 16-bit PCM WAV with rich diagnostics."""
        if self.ffmpeg_path:
            # First attempt: explicit first audio stream with tolerant error detection
            cmd = [
                self.ffmpeg_path,
                "-y",
                "-err_detect",
                "ignore_err",
                "-i",
                str(src),
                "-map",
                "0:a:0",
                "-vn",
                "-ac",
                "1",
                "-ar",
                "24000",
                "-c:a",
                "pcm_s16le",
                str(dst),
            ]
            try:
                proc = subprocess.run(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=90,
                )
            except subprocess.TimeoutExpired:
                return VoiceUploadResult(
                    ok=False,
                    error_code="DECODE_TIMEOUT",
                    title="音视频解析超时",
                    reason=f"解析「{src.name}」超过 90 秒未能完成，文件可能过长或编码异常。",
                    suggestions=[
                        "请截取 5~10 秒的人声片段后重新上传。",
                        "建议先转为标准 WAV（PCM）或 MP3 格式。",
                    ],
                )

            if proc.returncode == 0 and dst.exists() and dst.stat().st_size > 44:
                return VoiceUploadResult(ok=True, error_code="OK", title="转码成功", reason="")

            stderr_low = (proc.stderr or "").lower()
            stderr_tail = (proc.stderr or "").strip()[-400:]

            # Classify common failure reasons cleanly for humans
            if (
                "matches no streams" in stderr_low
                or "does not contain any stream" in stderr_low
                or "output file #0 does not contain any stream" in stderr_low
            ):
                return VoiceUploadResult(
                    ok=False,
                    error_code="NO_AUDIO_STREAM",
                    title="该视频/文件中没有检测到音轨",
                    reason=f"「{src.name}」仅包含画面或无有效音频流，无法提取人声作为参考音色。",
                    suggestions=[
                        "请检查原视频是否有声音（排除静音录屏或纯画面素材）。",
                        "请更换带有清晰人声的视频，或直接上传 WAV / MP3 人声音频文件。",
                    ],
                    detail=stderr_tail,
                )

            if (
                "invalid data found" in stderr_low
                or "could not find codec" in stderr_low
                or "moov atom not found" in stderr_low
                or "error opening input" in stderr_low
                or "end of file" in stderr_low
            ):
                return VoiceUploadResult(
                    ok=False,
                    error_code="DECODE_FAILED",
                    title="文件已损坏或编码格式异常",
                    reason=f"无法解码「{src.name}」：文件可能已损坏、下载不完整，或只是修改了后缀名的非音视频文件。",
                    suggestions=[
                        "请先用系统播放器/VLC 确认该文件能否正常播放出人声。",
                        "若原文件是伪装后缀（如把文本/图片改名为 .mp3），请上传真实音视频文件。",
                        "若文件编码特殊（如加密音频/残缺录屏），请先用剪映或格式工厂重新导出为标准 WAV 或 MP3。",
                    ],
                    detail=stderr_tail,
                )

            return VoiceUploadResult(
                ok=False,
                error_code="DECODE_FAILED",
                title="音视频转码解析失败",
                reason=f"系统在将「{src.name}」转换为标准 24kHz WAV 时失败。",
                suggestions=[
                    "请确认文件未损坏且包含正常人声音轨。",
                    "建议将文件重命名为不含特殊符号的名称，或转换为标准 WAV / MP3 后重新上传。",
                ],
                detail=stderr_tail,
            )

        # Fallback when FFmpeg is absent
        if src.suffix.lower() == ".wav":
            shutil.copy2(src, dst)
            return VoiceUploadResult(ok=True, error_code="OK", title="复制成功", reason="")

        return VoiceUploadResult(
            ok=False,
            error_code="FFMPEG_MISSING",
            title="未找到 FFmpeg 转码组件",
            reason=f"当前环境缺少 ffmpeg，无法解析 {src.suffix} 格式文件。",
            suggestions=[
                "请先直接上传标准 WAV 文件。",
                "或检查 01_runtime/ffmpeg/bin/ffmpeg.exe 是否完整。",
            ],
        )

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

    def add_voice_detailed(
        self,
        source_path: str | Path | None,
        name: str = "",
        description: str = "",
    ) -> VoiceUploadResult:
        """Validate, convert in isolated temp dir, quality-check, and atomically persist."""
        pre = self.precheck_upload(source_path)
        if not pre.ok:
            return pre

        src = Path(source_path).resolve()  # type: ignore[arg-type]
        display_name = name.strip() or src.stem

        # Transcode and validate completely OUTSIDE voice_dir so _load_index can never
        # auto-discover a partial or invalid WAV file.
        with tempfile.TemporaryDirectory(prefix="indextts_voice_") as tmp_dir:
            tmp_wav = Path(tmp_dir) / "converted.wav"
            conv = self._convert_to_wav(src, tmp_wav)
            if not conv.ok:
                return conv

            duration, rms = _probe_wav_metrics(tmp_wav)
            if duration < MIN_AUDIO_DURATION_SEC:
                return VoiceUploadResult(
                    ok=False,
                    error_code="AUDIO_TOO_SHORT",
                    title=f"音频时长过短（仅 {duration:.2f} 秒）",
                    reason=f"提取到的有效音频不足 {MIN_AUDIO_DURATION_SEC:.0f} 秒，无法稳定提取说话人音色特征。",
                    suggestions=[
                        "请上传 3~10 秒包含连续、清晰人声的音频或视频片段。",
                        "避免上传单个字或极短语气词的片段。",
                    ],
                )

            if rms < SILENCE_RMS_THRESHOLD:
                return VoiceUploadResult(
                    ok=False,
                    error_code="AUDIO_SILENT",
                    title="检测到音频几乎为静音（无人声能量）",
                    reason=f"文件「{src.name}」虽然时长为 {duration:.1f} 秒，但前 15 秒音量极低或完全静音（RMS={rms}）。",
                    suggestions=[
                        "请检查音频前段是否全是空白静音，或录音时麦克风未开启。",
                        "请裁剪掉开头的空白段，保留 3~10 秒有正常音量人声的部分后重新上传。",
                    ],
                )

            # Critical section: re-load index under lock, deduplicate name, move WAV into voice_dir, save index
            with self._lock:
                voices = self._load_index()
                existing_names = {v.name for v in voices}
                final_name = display_name
                idx = 2
                while final_name in existing_names:
                    final_name = f"{display_name}_{idx}"
                    idx += 1

                voice_id = uuid.uuid4().hex[:8]
                filename = f"{_safe_filename_stem(final_name)}_{voice_id}.wav"
                dst = self.voice_dir / filename

                # Atomic copy/replace into voice_dir
                fd, staging_name = tempfile.mkstemp(dir=str(self.voice_dir), prefix=".staging_", suffix=".tmp")
                os.close(fd)
                try:
                    shutil.copy2(tmp_wav, staging_name)
                    os.replace(staging_name, dst)
                except Exception:
                    if os.path.exists(staging_name):
                        try:
                            os.remove(staging_name)
                        except OSError:
                            pass
                    raise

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

        suggestions: List[str] = []
        extra = ""
        if duration > 10.0:
            extra = f"（时长 {duration:.1f}s > 10s，推理时将自动截取前 10 秒作为音色参考）"
            suggestions.append("如需更精准控制参考片段，建议裁剪为 3~10 秒纯人声后重新保存。")
        elif duration < 3.0:
            extra = f"（时长 {duration:.1f}s 偏短，建议 3~10 秒效果更稳）"

        return VoiceUploadResult(
            ok=True,
            error_code="OK",
            title=f"音色「{final_name}」已保存并解析成功",
            reason=f"已自动转换为标准 24kHz 单声道 WAV（时长 {duration:.1f}s）{extra}",
            suggestions=suggestions,
            profile=profile,
        )

    def add_voice(
        self,
        source_path: str | Path | None,
        name: str = "",
        description: str = "",
    ) -> Tuple[bool, str, Optional[VoiceProfile]]:
        """Backward-compatible wrapper around add_voice_detailed."""
        res = self.add_voice_detailed(source_path, name=name, description=description)
        return res.ok, res.summary_message, res.profile

    def delete_voice(self, voice_id: str) -> Tuple[bool, str]:
        if not voice_id:
            return False, "请先选择要删除的音色"
        with self._lock:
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
                try:
                    audio_path.unlink(missing_ok=True)
                except OSError:
                    pass
            self._save_index(remaining)
            return True, f"已删除音色「{target.name}」"
