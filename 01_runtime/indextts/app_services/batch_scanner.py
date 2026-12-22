"""Strict serial single-file .txt scanner for IndexTTS batch synthesis."""

from __future__ import annotations

import json
import logging
import os
import shutil
import tempfile
import threading
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from indextts.app_services.batch_properties import BatchConfigManager
from indextts.app_services.config_manager import _default_data_base
from indextts.app_services.synthesis_service import read_text_file


logger = logging.getLogger(__name__)

DEFAULT_SCANNER_STATE_FILE = _default_data_base() / "data" / "batch_scanner_state.json"


def _normalize_file_key(file_path: Path) -> str:
    """Return a canonical, OS-case-normalized key for a resolved file path."""
    return os.path.normcase(str(file_path.resolve()))


def _build_non_colliding_dest(done_dir: Path, filename: str) -> Path:
    """Return a destination path inside done_dir that never overwrites an existing file."""
    candidate = done_dir / filename
    if not candidate.exists():
        return candidate

    src_path = Path(filename)
    stem = src_path.stem
    suffix = src_path.suffix
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    ts_candidate = done_dir / f"{stem}_{ts}{suffix}"
    if not ts_candidate.exists():
        return ts_candidate

    counter = 1
    while True:
        numbered = done_dir / f"{stem}_{ts}_{counter}{suffix}"
        if not numbered.exists():
            return numbered
        counter += 1


class BatchTtsScanner:
    """Scans configured directories and synthesizes top-level .txt files strictly serially."""

    def __init__(
        self,
        config_manager: BatchConfigManager,
        synthesize_fn: Callable[[str, str, Path], Any],
        state_path: str | Path | None = None,
    ) -> None:
        if config_manager is None:
            raise ValueError("config_manager 不能为空")
        if not callable(synthesize_fn):
            raise ValueError("synthesize_fn 必须为可调用对象")

        self.config_manager = config_manager
        self.synthesize_fn = synthesize_fn
        if state_path is not None:
            self.state_path = Path(state_path).resolve()
        else:
            self.state_path = DEFAULT_SCANNER_STATE_FILE.resolve()

        self._scan_lock = threading.Lock()
        self._state_lock = threading.RLock()
        self._failed_files: Dict[str, Dict[str, Any]] = {}
        self._load_state()

    def is_busy(self) -> bool:
        """Return True if a scan_once() execution is currently in progress."""
        return self._scan_lock.locked()

    def get_failed_records(self) -> Dict[str, Dict[str, Any]]:
        """Return a shallow copy of persisted failed-file records."""
        with self._state_lock:
            return {k: dict(v) for k, v in self._failed_files.items()}

    def clear_failed_record(self, file_path: str | Path) -> bool:
        """Remove a persisted failed record for the given file path if present."""
        key = _normalize_file_key(Path(file_path))
        with self._state_lock:
            if key not in self._failed_files:
                return False
            del self._failed_files[key]
            self._save_state_locked()
            return True

    def _load_state(self) -> None:
        with self._state_lock:
            self._failed_files = {}
            if not self.state_path.exists():
                return
            try:
                raw = json.loads(self.state_path.read_text(encoding="utf-8"))
                failed_map = raw.get("failed_files", {}) if isinstance(raw, dict) else {}
                if isinstance(failed_map, dict):
                    for key, entry in failed_map.items():
                        if isinstance(key, str) and isinstance(entry, dict):
                            self._failed_files[key] = dict(entry)
            except Exception as exc:
                logger.warning("加载批量扫描状态文件失败，将重置为空状态 (%s): %s", self.state_path, exc)

    def _save_state_locked(self) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(
            {
                "version": 1,
                "failed_files": self._failed_files,
            },
            ensure_ascii=False,
            indent=2,
        )
        fd, tmp_name = tempfile.mkstemp(
            dir=str(self.state_path.parent),
            prefix=".batch_scanner_state_",
            suffix=".tmp",
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
                f.write(payload)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_name, self.state_path)
        except Exception:
            if os.path.exists(tmp_name):
                try:
                    os.remove(tmp_name)
                except OSError:
                    pass
            raise

    def _is_already_failed(self, file_key: str, mtime_ns: int, size: int) -> Optional[Dict[str, Any]]:
        with self._state_lock:
            rec = self._failed_files.get(file_key)
            if not rec:
                return None
            if (
                rec.get("status") == "failed"
                and rec.get("mtime_ns") == mtime_ns
                and rec.get("size") == size
            ):
                return dict(rec)
            return None

    def _mark_failed(
        self,
        file_key: str,
        txt_path: Path,
        voice_name: str,
        mtime_ns: int,
        size: int,
        error: str,
        error_type: str,
    ) -> Dict[str, Any]:
        record: Dict[str, Any] = {
            "status": "failed",
            "path": str(txt_path.resolve()),
            "voice": voice_name,
            "mtime_ns": mtime_ns,
            "size": size,
            "error": error,
            "error_type": error_type,
            "failed_at": datetime.now().isoformat(timespec="seconds"),
        }
        with self._state_lock:
            self._failed_files[file_key] = record
            self._save_state_locked()
        return dict(record)

    def _clear_failed_if_present(self, file_key: str) -> None:
        with self._state_lock:
            if file_key in self._failed_files:
                del self._failed_files[file_key]
                self._save_state_locked()

    def scan_once(self, blocking: bool = True) -> Dict[str, List[Dict[str, Any]]]:
        """Run a single strictly serial scan pass across all configured watch directories."""
        acquired = self._scan_lock.acquire(blocking=blocking)
        if not acquired:
            logger.info("批量扫描正在进行中，跳过本次并发重入调用")
            return {"processed": [], "failed": [], "skipped": []}

        try:
            return self._scan_once_locked()
        finally:
            self._scan_lock.release()

    def _scan_once_locked(self) -> Dict[str, List[Dict[str, Any]]]:
        processed: List[Dict[str, Any]] = []
        failed: List[Dict[str, Any]] = []
        skipped: List[Dict[str, Any]] = []

        watch_rules = self.config_manager.get_watch_rules()
        if not watch_rules:
            return {"processed": processed, "failed": failed, "skipped": skipped}

        scheduler_cfg = self.config_manager.get_scheduler_config()
        raw_output_dir = str(scheduler_cfg.get("output_dir", "") or "").strip()
        output_dir = Path(raw_output_dir).expanduser().resolve() if raw_output_dir else None

        ordered_rules = sorted(watch_rules.items(), key=lambda kv: os.path.normcase(kv[0]))
        for raw_watch_dir, voice_name in ordered_rules:
            watch_dir = Path(raw_watch_dir).expanduser().resolve()
            if not watch_dir.exists() or not watch_dir.is_dir():
                logger.warning("已配置的监听目录不存在或不是目录，跳过：%s", watch_dir)
                continue

            # Only top-level .txt files directly under watch_dir; never descend into done/ or other subdirs
            txt_files = sorted(
                (
                    entry
                    for entry in watch_dir.iterdir()
                    if entry.is_file() and entry.suffix.lower() == ".txt"
                ),
                key=lambda p: p.name,
            )

            for txt_path in txt_files:
                self._process_single_file(
                    watch_dir=watch_dir,
                    txt_path=txt_path,
                    voice_name=voice_name,
                    output_dir=output_dir,
                    processed=processed,
                    failed=failed,
                    skipped=skipped,
                )

        return {"processed": processed, "failed": failed, "skipped": skipped}

    def _process_single_file(
        self,
        watch_dir: Path,
        txt_path: Path,
        voice_name: str,
        output_dir: Optional[Path],
        processed: List[Dict[str, Any]],
        failed: List[Dict[str, Any]],
        skipped: List[Dict[str, Any]],
    ) -> None:
        try:
            stat = txt_path.stat()
        except FileNotFoundError:
            logger.warning("扫描期间文件已不存在，跳过：%s", txt_path)
            skipped.append({"path": str(txt_path), "reason": "file_missing"})
            return
        except OSError as exc:
            logger.error("读取文件元数据失败 (%s): %s", txt_path, exc)
            failed.append(
                {
                    "status": "failed",
                    "path": str(txt_path),
                    "voice": voice_name,
                    "error": str(exc),
                    "error_type": type(exc).__name__,
                }
            )
            return

        file_key = _normalize_file_key(txt_path)
        mtime_ns = stat.st_mtime_ns
        size = stat.st_size

        prev_failed = self._is_already_failed(file_key, mtime_ns=mtime_ns, size=size)
        if prev_failed is not None:
            logger.debug("文件已标记失败且签名未变，跳过重复处理：%s", txt_path)
            skipped.append(
                {
                    "path": str(txt_path.resolve()),
                    "voice": voice_name,
                    "reason": "previously_failed",
                    "error": prev_failed.get("error", ""),
                }
            )
            return

        # 1. Read & validate non-empty text
        try:
            text = read_text_file(txt_path)
        except Exception as exc:
            logger.exception("读取文本文件失败 [file=%s, voice=%s]: %s", txt_path, voice_name, exc)
            rec = self._mark_failed(
                file_key=file_key,
                txt_path=txt_path,
                voice_name=voice_name,
                mtime_ns=mtime_ns,
                size=size,
                error=f"读取文本失败：{exc}",
                error_type=type(exc).__name__,
            )
            failed.append(rec)
            return

        if not text or not text.strip():
            err_msg = "文本文件为空或仅包含空白字符，无法进行语音合成"
            logger.error("空文本文件已跳过并标记失败 [file=%s, voice=%s]", txt_path, voice_name)
            rec = self._mark_failed(
                file_key=file_key,
                txt_path=txt_path,
                voice_name=voice_name,
                mtime_ns=mtime_ns,
                size=size,
                error=err_msg,
                error_type="EmptyTextError",
            )
            failed.append(rec)
            return

        if output_dir is None:
            err_msg = "未配置合法的输出目录 output_dir"
            logger.error("输出目录未配置，无法合成 [file=%s, voice=%s]", txt_path, voice_name)
            rec = self._mark_failed(
                file_key=file_key,
                txt_path=txt_path,
                voice_name=voice_name,
                mtime_ns=mtime_ns,
                size=size,
                error=err_msg,
                error_type="ValueError",
            )
            failed.append(rec)
            return

        # 2. Synthesize single file strictly serially
        output_wav = output_dir / f"{txt_path.stem}.wav"
        try:
            output_dir.mkdir(parents=True, exist_ok=True)
            synth_ret = self.synthesize_fn(text, voice_name, output_wav)
            actual_wav = Path(synth_ret) if isinstance(synth_ret, (str, Path)) else output_wav
            if not actual_wav.exists() or not actual_wav.is_file():
                raise RuntimeError(f"合成函数未生成有效音频文件：{actual_wav}")
        except Exception as exc:
            logger.exception(
                "批量语音合成失败 [file=%s, voice=%s, output=%s]: %s",
                txt_path,
                voice_name,
                output_wav,
                exc,
            )
            rec = self._mark_failed(
                file_key=file_key,
                txt_path=txt_path,
                voice_name=voice_name,
                mtime_ns=mtime_ns,
                size=size,
                error=str(exc),
                error_type=type(exc).__name__,
            )
            failed.append(rec)
            return

        # 3. Archive source .txt into watch_dir/done/ without overwriting existing files
        try:
            done_dir = watch_dir / "done"
            done_dir.mkdir(parents=True, exist_ok=True)
            archived_path = _build_non_colliding_dest(done_dir, txt_path.name)
            shutil.move(str(txt_path), str(archived_path))
        except Exception as exc:
            logger.exception(
                "音频已生成但归档源文本至 done/ 失败 [file=%s, output=%s]: %s",
                txt_path,
                actual_wav,
                exc,
            )
            rec = self._mark_failed(
                file_key=file_key,
                txt_path=txt_path,
                voice_name=voice_name,
                mtime_ns=mtime_ns,
                size=size,
                error=f"归档至 done/ 失败：{exc}",
                error_type=type(exc).__name__,
            )
            failed.append(rec)
            return

        self._clear_failed_if_present(file_key)
        processed.append(
            {
                "status": "done",
                "source_path": str(txt_path.resolve()),
                "archived_path": str(archived_path.resolve()),
                "output_wav": str(actual_wav.resolve()),
                "voice": voice_name,
            }
        )
