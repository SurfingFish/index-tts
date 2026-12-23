"""Integrated batch TTS automation service wiring F01-F03 with IndexTTS services."""

from __future__ import annotations

import atexit
import logging
import math
import os
import shutil
import subprocess
import tempfile
import threading
import weakref
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from indextts.app_services.batch_properties import BatchConfigManager
from indextts.app_services.batch_scanner import BatchTtsScanner
from indextts.app_services.batch_scheduler import BatchTtsScheduler
from indextts.app_services.config_manager import ConfigManager, PROJECT_ROOT
from indextts.app_services.synthesis_service import SynthesisService
from indextts.app_services.voice_library import VoiceLibraryManager, VoiceProfile


logger = logging.getLogger(__name__)

_ACTIVE_SERVICES: "weakref.WeakSet[BatchAutomationService]" = weakref.WeakSet()
_ACTIVE_SERVICES_LOCK = threading.Lock()


def _find_ffmpeg() -> Optional[str]:
    """Locate bundled FFmpeg executable first, falling back to system PATH."""
    bundled = PROJECT_ROOT / "ffmpeg" / "bin" / "ffmpeg.exe"
    if bundled.exists():
        return str(bundled)
    return shutil.which("ffmpeg")


def _atomic_copy_wav(src: Path, dst: Path) -> Path:
    """Atomically copy a WAV file without modifying its audio samples."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.resolve() == dst.resolve():
        return dst
    fd, tmp_name = tempfile.mkstemp(
        dir=str(dst.parent),
        prefix=".batch_wav_",
        suffix=".tmp.wav",
    )
    os.close(fd)
    try:
        shutil.copy2(src, tmp_name)
        os.replace(tmp_name, dst)
    except Exception:
        if os.path.exists(tmp_name):
            try:
                os.remove(tmp_name)
            except OSError:
                pass
        raise
    return dst


def prepare_speed_reference_wav(
    orig_ref_wav: str | Path,
    speed_factor: float = 1.0,
    cache_dir: str | Path | None = None,
    timeout_sec: int = 30,
) -> Path:
    """Prepare a tempo-adjusted reference prompt WAV (Plan B) using time-domain atempo.

    By adjusting only the short 5~10s reference prompt and letting IndexTTS + BigVGAN
    synthesise the target speech natively (with ZERO post-processing on the output WAV),
    the generated voice keeps natural prosody and timbre without phase-vocoder artifacts.
    """
    src = Path(orig_ref_wav).expanduser().resolve()
    if not src.exists() or not src.is_file() or src.stat().st_size <= 0:
        raise RuntimeError(f"参考音色音频不存在或为空：{src}")

    try:
        factor = float(speed_factor)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"无效的语速倍率：{speed_factor}") from exc
    if math.isnan(factor) or math.isinf(factor) or factor <= 0:
        raise ValueError(f"语速倍率必须为正数：{speed_factor}")

    if abs(factor - 1.0) < 1e-3:
        return src

    ffmpeg_bin = _find_ffmpeg()
    if not ffmpeg_bin:
        raise RuntimeError("未找到 ffmpeg 可执行文件，无法预处理参考音色语速")

    st = src.stat()
    target_cache_dir = (
        Path(cache_dir).expanduser().resolve()
        if cache_dir is not None
        else (src.parent / ".speed_ref_cache").resolve()
    )
    target_cache_dir.mkdir(parents=True, exist_ok=True)
    speed_tag = f"{int(round(factor * 100)):03d}"
    cached_wav = target_cache_dir / f"{src.stem}_{st.st_size}_{st.st_mtime_ns}_s{speed_tag}.wav"
    if cached_wav.exists() and cached_wav.is_file() and cached_wav.stat().st_size > 44:
        return cached_wav

    fd, tmp_name = tempfile.mkstemp(
        dir=str(target_cache_dir),
        prefix=".ref_speed_",
        suffix=".tmp.wav",
    )
    os.close(fd)
    tmp_path = Path(tmp_name)

    cmd = [
        ffmpeg_bin,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(src),
        "-af",
        f"atempo={factor:.2f}",
        "-ar",
        "24000",
        "-ac",
        "1",
        "-c:a",
        "pcm_s16le",
        str(tmp_path),
    ]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_sec,
            check=False,
        )
        if proc.returncode != 0 or not tmp_path.exists() or tmp_path.stat().st_size <= 44:
            err = (proc.stderr or "").strip()
            raise RuntimeError(f"参考音色语速预处理失败 (rc={proc.returncode}): {err}")
        os.replace(tmp_path, cached_wav)
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise

    return cached_wav


def apply_speech_speed_wav(
    input_wav: str | Path,
    output_wav: str | Path,
    speed_factor: float = 1.0,
    timeout_sec: int = 120,
) -> Path:
    """Backward-compatible lossless copy helper (or time-domain atempo if explicitly requested)."""
    src = Path(input_wav).expanduser().resolve()
    dst = Path(output_wav).expanduser().resolve()
    if abs(float(speed_factor) - 1.0) < 1e-3:
        return _atomic_copy_wav(src, dst)
    prepared = prepare_speed_reference_wav(src, speed_factor=speed_factor, cache_dir=dst.parent, timeout_sec=timeout_sec)
    return _atomic_copy_wav(prepared, dst)


def _shutdown_all_services() -> None:
    """Best-effort shutdown hook ensuring no background scheduler threads leak at process exit."""
    with _ACTIVE_SERVICES_LOCK:
        services = list(_ACTIVE_SERVICES)
    for svc in services:
        try:
            svc.stop_scheduler(timeout=5.0)
        except Exception:
            logger.exception("进程退出时停止批量自动化调度器失败")


atexit.register(_shutdown_all_services)


class BatchAutomationService:
    """High-level batch TTS automation service shared with the WebUI and manual inference lock."""

    def __init__(
        self,
        config_manager: ConfigManager,
        voice_library: VoiceLibraryManager,
        synthesis_service: SynthesisService,
        infer_lock: Optional[threading.Lock] = None,
        properties_path: str | Path | None = None,
        state_path: str | Path | None = None,
        fast_mode: bool = True,
    ) -> None:
        if config_manager is None:
            raise ValueError("config_manager 不能为空")
        if voice_library is None:
            raise ValueError("voice_library 不能为空")
        if synthesis_service is None:
            raise ValueError("synthesis_service 不能为空")

        self.config_manager = config_manager
        self.voice_library = voice_library
        self.synthesis_service = synthesis_service
        self.infer_lock = infer_lock if infer_lock is not None else threading.Lock()
        self.fast_mode = bool(fast_mode)

        self.properties_path = self._resolve_properties_path(properties_path)
        self.state_path = self._resolve_state_path(state_path)

        self._control_lock = threading.RLock()

        self.batch_config = BatchConfigManager(
            properties_path=self.properties_path,
            valid_voices_provider=self.voice_library,
        )
        self.scanner = BatchTtsScanner(
            config_manager=self.batch_config,
            synthesize_fn=self._synthesize_for_batch,
            state_path=self.state_path,
        )
        self.scheduler = BatchTtsScheduler(
            config_manager=self.batch_config,
            scanner=self.scanner,
            use_event_watcher=True,
        )

        with _ACTIVE_SERVICES_LOCK:
            _ACTIVE_SERVICES.add(self)

    def _resolve_properties_path(self, explicit_path: str | Path | None) -> Path:
        if explicit_path is not None and str(explicit_path).strip():
            return Path(str(explicit_path).strip()).expanduser().resolve()

        env_path = (os.environ.get("INDEXTTS_BATCH_PROPERTIES") or "").strip()
        if env_path:
            return Path(env_path).expanduser().resolve()

        return (self.config_manager.config_path.parent / "application.properties").resolve()

    def _resolve_state_path(self, explicit_path: str | Path | None) -> Path:
        if explicit_path is not None and str(explicit_path).strip():
            return Path(str(explicit_path).strip()).expanduser().resolve()

        return (self.properties_path.parent / "batch_scanner_state.json").resolve()

    def _resolve_voice_profile(self, voice_identifier: str) -> VoiceProfile:
        target = str(voice_identifier or "").strip()
        if not target:
            raise ValueError("音色名称或 ID 不能为空")

        voices = self.voice_library.list_voices()
        for voice in voices:
            if voice.id == target:
                return voice
        for voice in voices:
            if voice.name == target:
                return voice

        raise ValueError(f"音色「{target}」在音色库中不存在或已被删除")

    def _synthesize_for_batch(self, text: str, voice_name: str, output_wav_path: Path) -> Path:
        """Synthesize one batch .txt item using Plan B prompt-speed cloning (zero output post-processing)."""
        profile = self._resolve_voice_profile(voice_name)
        target_wav = Path(output_wav_path).expanduser().resolve()

        speed_factor = float(
            self.batch_config.get_scheduler_config().get("speech_speed_factor", 1.0)
        )
        orig_ref_path = self.voice_library.get_voice_audio_path(profile.id)
        if not orig_ref_path:
            raise RuntimeError(f"音色「{profile.name}」的参考音频文件已丢失")

        ref_override: Optional[Path] = None
        if abs(speed_factor - 1.0) >= 1e-3:
            ref_cache_dir = self.properties_path.parent / ".speed_ref_cache"
            ref_override = prepare_speed_reference_wav(
                orig_ref_path,
                speed_factor=speed_factor,
                cache_dir=ref_cache_dir,
            )

        with self.infer_lock:
            result = self.synthesis_service.synthesize(
                voice_id=profile.id,
                text=text,
                task_label=target_wav.stem,
                fast_mode=self.fast_mode,
                ref_audio_override=ref_override,
            )

        src_wav = Path(result.final_audio_path).resolve()
        if not src_wav.exists() or not src_wav.is_file() or src_wav.stat().st_size <= 0:
            raise RuntimeError(f"合成结果音频不存在或为空：{src_wav}")

        # Plan B: zero post-processing on synthesized output; lossless atomic copy
        _atomic_copy_wav(src_wav, target_wav)

        if not target_wav.exists() or not target_wav.is_file() or target_wav.stat().st_size <= 0:
            raise RuntimeError(f"目标输出音频校验失败（不存在或为空）：{target_wav}")

        return target_wav

    def get_snapshot(self) -> Dict[str, Any]:
        """Return a WebUI-friendly snapshot of configuration, rules, voices, and runtime state."""
        rules = self.batch_config.get_watch_rules()
        watch_rules_rows: List[List[str]] = [
            [watch_dir, voice_name]
            for watch_dir, voice_name in sorted(
                rules.items(),
                key=lambda kv: os.path.normcase(kv[0]),
            )
        ]

        voice_names: List[str] = [v.name for v in self.voice_library.list_voices()]

        failed_map = self.scanner.get_failed_records()
        failed_records: List[Dict[str, Any]] = sorted(
            (dict(rec) for rec in failed_map.values()),
            key=lambda r: (str(r.get("failed_at", "")), str(r.get("path", ""))),
            reverse=True,
        )

        sched_cfg = self.batch_config.get_scheduler_config()

        return {
            "properties_path": str(self.properties_path),
            "scheduler_config": sched_cfg,
            "speech_speed": sched_cfg.get("speech_speed", "normal"),
            "speech_speed_factor": sched_cfg.get("speech_speed_factor", 1.0),
            "speech_speed_label": sched_cfg.get("speech_speed_label", ""),
            "watch_rules_rows": watch_rules_rows,
            "status": self.scheduler.get_status(),
            "voice_names": voice_names,
            "failed_records": failed_records,
            "current_file": self.scanner.get_current_file(),
            "recent_records": self.scanner.get_recent_records(),
            "stats": self.scanner.get_stats(),
        }

    def set_speech_speed(self, speech_speed: str) -> Tuple[bool, str]:
        """Update and persist the batch speech speed preset immediately."""
        with self._control_lock:
            return self.batch_config.set_speech_speed(speech_speed)

    def save_scheduler_settings(
        self,
        enabled: bool,
        interval_sec: float,
        output_dir: str,
        speech_speed: Optional[str] = None,
    ) -> Tuple[bool, str]:
        """Persist scheduler settings and reconcile running scheduler state safely."""
        with self._control_lock:
            prev_cfg = self.batch_config.get_scheduler_config()
            prev_interval = prev_cfg.get("interval_sec")
            was_running = bool(self.scheduler.get_status().get("running", False))

            ok, msg = self.batch_config.set_scheduler(
                enabled=enabled,
                interval_sec=interval_sec,
                output_dir=output_dir,
                speech_speed=speech_speed,
            )
            if not ok:
                return False, msg

            new_cfg = self.batch_config.get_scheduler_config()
            new_enabled = bool(new_cfg.get("enabled", False))
            new_interval = new_cfg.get("interval_sec")

            if not new_enabled:
                if was_running:
                    stopped = self.scheduler.stop(timeout=5.0)
                    if stopped:
                        return True, f"{msg}（定时调度已停止）"
                    return True, f"{msg}（已请求停止定时调度，当前任务正在收尾）"
                return True, msg

            if was_running and prev_interval != new_interval:
                self.scheduler.stop(timeout=5.0)
                started = self.scheduler.start()
                if started:
                    return True, f"{msg}（定时调度已按新间隔 {new_interval} 秒重启）"
                return True, f"{msg}（配置已保存，但重启调度器未成功）"

            return True, msg

    def add_or_update_rule(self, watch_dir: str, voice_name: str) -> Tuple[bool, str]:
        """Add or update a watch directory to voice mapping rule."""
        with self._control_lock:
            ok, msg = self.batch_config.set_watch_rule(watch_dir, voice_name)
            if ok and self.scheduler.get_status().get("running", False):
                self.scheduler.reload_watchers()
            return ok, msg

    def delete_rule(self, watch_dir: str) -> Tuple[bool, str]:
        """Remove a configured watch directory mapping rule."""
        with self._control_lock:
            ok, msg = self.batch_config.remove_watch_rule(watch_dir)
            if ok and self.scheduler.get_status().get("running", False):
                self.scheduler.reload_watchers()
            return ok, msg

    def start_scheduler(self) -> Tuple[bool, str]:
        """Start the background periodic batch TTS scheduler."""
        with self._control_lock:
            status = self.scheduler.get_status()
            if status.get("running", False):
                return True, "后台批量调度器已在运行中"

            cfg = self.batch_config.get_scheduler_config()
            if not cfg.get("enabled", False):
                return False, "定时开关未启用，请先勾选启用并保存配置后再启动"
            if not str(cfg.get("output_dir", "") or "").strip():
                return False, "尚未配置合法的输出目录，请先保存定时调度配置"

            started = self.scheduler.start()
            if started:
                return True, f"后台批量调度器已启动（间隔 {cfg.get('interval_sec')} 秒）"
            return False, "后台批量调度器启动失败，请检查开关与扫描间隔配置"

    def stop_scheduler(self, timeout: float = 5.0) -> Tuple[bool, str]:
        """Stop the background periodic batch TTS scheduler cleanly."""
        with self._control_lock:
            stopped = self.scheduler.stop(timeout=timeout)
            if stopped:
                return True, "后台批量调度器已安全停止"
            return False, f"后台批量调度器在 {timeout} 秒内未能完全退出，仍有任务正在执行"

    def trigger_manual_scan(self, wait: bool = False) -> Tuple[bool, str]:
        """Trigger a single manual scan either asynchronously or synchronously."""
        if not wait:
            dispatched = self.scheduler.trigger_once_nonblocking()
            if not dispatched:
                return False, "当前有批量任务正在执行，已跳过本次触发"
            return True, "已触发一次后台批量扫描"

        # Synchronous execution in calling thread, sharing scheduler's non-reentrant execution guard
        if not self.scheduler._exec_lock.acquire(blocking=False):
            return False, "当前有批量任务正在执行，已跳过本次触发"

        error_msg: Optional[str] = None
        try:
            summary = self.scanner.scan_once(blocking=False)
            processed_cnt = len(summary.get("processed", []))
            filtered_cnt = len(summary.get("filtered", []))
            failed_cnt = len(summary.get("failed", []))
            skipped_cnt = len(summary.get("skipped", []))
            return (
                True,
                f"手动扫描完成：成功 {processed_cnt} 个，过滤 {filtered_cnt} 个，失败 {failed_cnt} 个，跳过 {skipped_cnt} 个",
            )
        except Exception as exc:
            error_msg = f"{type(exc).__name__}: {exc}"
            logger.exception("手动批量扫描执行异常: %s", exc)
            return False, f"手动扫描执行异常：{exc}"
        finally:
            finished_at = datetime.now().isoformat(timespec="seconds")
            with self.scheduler._state_lock:
                self.scheduler._total_runs += 1
                self.scheduler._last_error = error_msg
                self.scheduler._last_run_at = finished_at
                self.scheduler._exec_lock.release()
