"""Strict serial single-file .txt scanner for IndexTTS batch synthesis."""

from __future__ import annotations

import ctypes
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
DEFAULT_MAX_TEXT_CHARS = 100_000
DEFAULT_RECENT_RECORDS_MAX = 500

_GENERIC_READ = 0x80000000
_FILE_SHARE_READ = 0x00000001
_OPEN_EXISTING = 3
_FILE_ATTRIBUTE_NORMAL = 0x00000080

if os.name == "nt":
    from ctypes import wintypes

    _INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value
    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

    _CreateFileW = _kernel32.CreateFileW
    _CreateFileW.argtypes = [
        wintypes.LPCWSTR,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.LPVOID,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.HANDLE,
    ]
    _CreateFileW.restype = wintypes.HANDLE

    _CloseHandle = _kernel32.CloseHandle
    _CloseHandle.argtypes = [wintypes.HANDLE]
    _CloseHandle.restype = wintypes.BOOL
else:  # pragma: no cover - non-Windows fallback
    _INVALID_HANDLE_VALUE = -1
    _CreateFileW = None
    _CloseHandle = None


class _WindowsExclusiveFileLock:
    """Hold a Windows kernel handle sharing read-only to block external write/delete/rename."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._handle: Optional[int] = None

    def __enter__(self) -> "_WindowsExclusiveFileLock":
        if os.name != "nt" or _CreateFileW is None:
            return self

        handle = _CreateFileW(
            str(self.path),
            _GENERIC_READ,
            _FILE_SHARE_READ,
            None,
            _OPEN_EXISTING,
            _FILE_ATTRIBUTE_NORMAL,
            None,
        )
        if handle is None or handle == 0 or handle == _INVALID_HANDLE_VALUE:
            err = ctypes.get_last_error()
            raise ctypes.WinError(err)

        self._handle = handle
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool:
        self.close()
        return False

    def close(self) -> None:
        if self._handle is not None and _CloseHandle is not None:
            handle = self._handle
            self._handle = None
            try:
                _CloseHandle(handle)
            except Exception:
                logger.exception("释放 Windows 文件独占锁句柄失败：%s", self.path)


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
        max_text_chars: int = DEFAULT_MAX_TEXT_CHARS,
    ) -> None:
        if config_manager is None:
            raise ValueError("config_manager 不能为空")
        if not callable(synthesize_fn):
            raise ValueError("synthesize_fn 必须为可调用对象")
        if isinstance(max_text_chars, bool) or not isinstance(max_text_chars, int) or max_text_chars <= 0:
            raise ValueError("max_text_chars 必须为正整数")

        self.config_manager = config_manager
        self.synthesize_fn = synthesize_fn
        self.max_text_chars = int(max_text_chars)
        if state_path is not None:
            self.state_path = Path(state_path).resolve()
        else:
            self.state_path = DEFAULT_SCANNER_STATE_FILE.resolve()

        self._scan_lock = threading.Lock()
        self._state_lock = threading.RLock()
        self._failed_files: Dict[str, Dict[str, Any]] = {}
        self._filtered_files: Dict[str, Dict[str, Any]] = {}
        self._recent_records: List[Dict[str, Any]] = []
        self._stats: Dict[str, int] = {"completed": 0, "filtered": 0, "failed": 0}
        self._current_file: Optional[str] = None
        self._load_state()

    def is_busy(self) -> bool:
        """Return True if a scan_once() execution is currently in progress."""
        return self._scan_lock.locked()

    def get_current_file(self) -> Optional[str]:
        """Return the file path currently being processed, or None when idle."""
        with self._state_lock:
            return self._current_file

    def _set_current_file(self, file_path: Optional[str]) -> None:
        with self._state_lock:
            self._current_file = file_path

    def get_recent_records(self, limit: int = 50) -> List[Dict[str, Any]]:
        """Return the most recent processing records in reverse chronological order."""
        if limit <= 0:
            return []
        with self._state_lock:
            return [dict(rec) for rec in reversed(self._recent_records[-limit:])]

    def get_stats(self) -> Dict[str, Any]:
        """Return cumulative completed/filtered/failed counters and current_file."""
        with self._state_lock:
            return {
                "completed": int(self._stats.get("completed", 0)),
                "filtered": int(self._stats.get("filtered", 0)),
                "failed": int(self._stats.get("failed", 0)),
                "current_file": self._current_file,
            }

    def get_failed_records(self) -> Dict[str, Dict[str, Any]]:
        """Return a shallow copy of persisted failed-file records."""
        with self._state_lock:
            return {k: dict(v) for k, v in self._failed_files.items()}

    def get_filtered_records(self) -> Dict[str, Dict[str, Any]]:
        """Return a shallow copy of persisted filtered-file records."""
        with self._state_lock:
            return {k: dict(v) for k, v in self._filtered_files.items()}

    def clear_failed_record(self, file_path: str | Path) -> bool:
        """Remove a persisted failed record for the given file path if present."""
        key = _normalize_file_key(Path(file_path))
        with self._state_lock:
            if key not in self._failed_files:
                return False
            del self._failed_files[key]
            self._save_state_locked()
            return True

    def clear_filtered_record(self, file_path: str | Path) -> bool:
        """Remove a persisted filtered record for the given file path if present."""
        key = _normalize_file_key(Path(file_path))
        with self._state_lock:
            if key not in self._filtered_files:
                return False
            del self._filtered_files[key]
            self._save_state_locked()
            return True

    def _load_state(self) -> None:
        with self._state_lock:
            self._failed_files = {}
            self._filtered_files = {}
            self._recent_records = []
            self._stats = {"completed": 0, "filtered": 0, "failed": 0}
            if not self.state_path.exists():
                return
            try:
                raw = json.loads(self.state_path.read_text(encoding="utf-8"))
                if not isinstance(raw, dict):
                    return
                failed_map = raw.get("failed_files", {})
                if isinstance(failed_map, dict):
                    for key, entry in failed_map.items():
                        if isinstance(key, str) and isinstance(entry, dict):
                            self._failed_files[key] = dict(entry)

                filtered_map = raw.get("filtered_files", {})
                if isinstance(filtered_map, dict):
                    for key, entry in filtered_map.items():
                        if isinstance(key, str) and isinstance(entry, dict):
                            self._filtered_files[key] = dict(entry)

                recent_list = raw.get("recent_records", [])
                if isinstance(recent_list, list):
                    self._recent_records = [
                        dict(item) for item in recent_list if isinstance(item, dict)
                    ][-DEFAULT_RECENT_RECORDS_MAX:]

                stats_map = raw.get("stats", {})
                if isinstance(stats_map, dict):
                    for field in ("completed", "filtered", "failed"):
                        val = stats_map.get(field, 0)
                        if isinstance(val, int) and not isinstance(val, bool) and val >= 0:
                            self._stats[field] = val
            except Exception as exc:
                logger.warning("加载批量扫描状态文件失败，将重置为空状态 (%s): %s", self.state_path, exc)

    def _save_state_locked(self) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(
            {
                "version": 2,
                "failed_files": self._failed_files,
                "filtered_files": self._filtered_files,
                "recent_records": self._recent_records[-DEFAULT_RECENT_RECORDS_MAX:],
                "stats": self._stats,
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

    def _append_recent_record_locked(
        self,
        *,
        txt_path: Path,
        watch_dir: Path,
        voice_name: str,
        status: str,
        size_bytes: int,
        char_count: int,
        detail: str,
        timestamp: Optional[str] = None,
    ) -> Dict[str, Any]:
        ts = timestamp or datetime.now().isoformat(timespec="seconds")
        try:
            resolved_file = str(txt_path.resolve())
        except OSError:
            resolved_file = str(txt_path)
        try:
            resolved_watch = str(watch_dir.resolve())
        except OSError:
            resolved_watch = str(watch_dir)

        entry: Dict[str, Any] = {
            "filename": txt_path.name,
            "file_path": resolved_file,
            "watch_dir": resolved_watch,
            "voice_name": voice_name,
            "status": status,
            "size_bytes": int(size_bytes),
            "char_count": int(char_count),
            "detail": detail,
            "timestamp": ts,
        }
        self._recent_records.append(entry)
        if len(self._recent_records) > DEFAULT_RECENT_RECORDS_MAX:
            del self._recent_records[:-DEFAULT_RECENT_RECORDS_MAX]
        if status in self._stats:
            self._stats[status] = int(self._stats.get(status, 0)) + 1
        return entry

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

    def _is_already_filtered(self, file_key: str, mtime_ns: int, size: int) -> Optional[Dict[str, Any]]:
        with self._state_lock:
            rec = self._filtered_files.get(file_key)
            if not rec:
                return None
            if (
                rec.get("status") == "filtered"
                and rec.get("mtime_ns") == mtime_ns
                and rec.get("size") == size
            ):
                return dict(rec)
            return None

    def _mark_filtered(
        self,
        file_key: str,
        watch_dir: Path,
        txt_path: Path,
        voice_name: str,
        mtime_ns: int,
        size: int,
        char_count: int,
        reason: str,
    ) -> Dict[str, Any]:
        ts = datetime.now().isoformat(timespec="seconds")
        resolved_path = str(txt_path.resolve())
        resolved_watch = str(watch_dir.resolve())
        record: Dict[str, Any] = {
            "status": "filtered",
            "filename": txt_path.name,
            "path": resolved_path,
            "file_path": resolved_path,
            "watch_dir": resolved_watch,
            "voice": voice_name,
            "voice_name": voice_name,
            "mtime_ns": mtime_ns,
            "size": size,
            "size_bytes": size,
            "char_count": char_count,
            "reason": reason,
            "detail": reason,
            "filtered_at": ts,
            "timestamp": ts,
        }
        with self._state_lock:
            self._failed_files.pop(file_key, None)
            self._filtered_files[file_key] = record
            self._append_recent_record_locked(
                txt_path=txt_path,
                watch_dir=watch_dir,
                voice_name=voice_name,
                status="filtered",
                size_bytes=size,
                char_count=char_count,
                detail=reason,
                timestamp=ts,
            )
            self._save_state_locked()
        return dict(record)

    def _mark_failed(
        self,
        file_key: str,
        watch_dir: Path,
        txt_path: Path,
        voice_name: str,
        mtime_ns: int,
        size: int,
        error: str,
        error_type: str,
        char_count: int = 0,
    ) -> Dict[str, Any]:
        ts = datetime.now().isoformat(timespec="seconds")
        record: Dict[str, Any] = {
            "status": "failed",
            "path": str(txt_path.resolve()),
            "voice": voice_name,
            "mtime_ns": mtime_ns,
            "size": size,
            "error": error,
            "error_type": error_type,
            "failed_at": ts,
        }
        with self._state_lock:
            self._filtered_files.pop(file_key, None)
            self._failed_files[file_key] = record
            self._append_recent_record_locked(
                txt_path=txt_path,
                watch_dir=watch_dir,
                voice_name=voice_name,
                status="failed",
                size_bytes=size,
                char_count=char_count,
                detail=error,
                timestamp=ts,
            )
            self._save_state_locked()
        return dict(record)

    def _record_completed(
        self,
        file_key: str,
        watch_dir: Path,
        txt_path: Path,
        voice_name: str,
        size: int,
        char_count: int,
        actual_wav: Path,
        archived_path: Path,
    ) -> None:
        detail = f"已生成 {actual_wav.name} 并归档至 done/{archived_path.name}"
        with self._state_lock:
            self._failed_files.pop(file_key, None)
            self._filtered_files.pop(file_key, None)
            self._append_recent_record_locked(
                txt_path=txt_path,
                watch_dir=watch_dir,
                voice_name=voice_name,
                status="completed",
                size_bytes=size,
                char_count=char_count,
                detail=detail,
            )
            self._save_state_locked()

    def scan_once(self, blocking: bool = True) -> Dict[str, List[Dict[str, Any]]]:
        """Run a single strictly serial scan pass across all configured watch directories."""
        acquired = self._scan_lock.acquire(blocking=blocking)
        if not acquired:
            logger.info("批量扫描正在进行中，跳过本次并发重入调用")
            return {"processed": [], "filtered": [], "failed": [], "skipped": []}

        try:
            return self._scan_once_locked()
        finally:
            self._scan_lock.release()

    def _scan_once_locked(self) -> Dict[str, List[Dict[str, Any]]]:
        processed: List[Dict[str, Any]] = []
        filtered: List[Dict[str, Any]] = []
        failed: List[Dict[str, Any]] = []
        skipped: List[Dict[str, Any]] = []

        watch_rules = self.config_manager.get_watch_rules()
        if not watch_rules:
            return {
                "processed": processed,
                "filtered": filtered,
                "failed": failed,
                "skipped": skipped,
            }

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
                    filtered=filtered,
                    failed=failed,
                    skipped=skipped,
                )

        return {
            "processed": processed,
            "filtered": filtered,
            "failed": failed,
            "skipped": skipped,
        }

    def _process_single_file(
        self,
        watch_dir: Path,
        txt_path: Path,
        voice_name: str,
        output_dir: Optional[Path],
        processed: List[Dict[str, Any]],
        filtered: List[Dict[str, Any]],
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
            with self._state_lock:
                self._append_recent_record_locked(
                    txt_path=txt_path,
                    watch_dir=watch_dir,
                    voice_name=voice_name,
                    status="failed",
                    size_bytes=0,
                    char_count=0,
                    detail=str(exc),
                )
                self._save_state_locked()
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

        prev_filtered = self._is_already_filtered(file_key, mtime_ns=mtime_ns, size=size)
        if prev_filtered is not None:
            logger.debug("文件已过滤且签名未变，跳过重复处理：%s", txt_path)
            skipped.append(
                {
                    "path": str(txt_path.resolve()),
                    "voice": voice_name,
                    "reason": "previously_filtered",
                    "detail": prev_filtered.get("reason", ""),
                }
            )
            return

        # 0. Admission filter: 0-byte empty files are filtered immediately without synthesis
        if size == 0:
            reason = "文件大小为 0 字节，已过滤"
            logger.info("0 字节空文件已过滤 [file=%s, voice=%s]", txt_path, voice_name)
            rec = self._mark_filtered(
                file_key=file_key,
                watch_dir=watch_dir,
                txt_path=txt_path,
                voice_name=voice_name,
                mtime_ns=mtime_ns,
                size=size,
                char_count=0,
                reason=reason,
            )
            filtered.append(rec)
            return

        actual_wav: Optional[Path] = None
        char_count = 0
        self._set_current_file(str(txt_path.resolve()))
        try:
            # Hold OS-level exclusive write/delete lock across text read + synthesis
            try:
                lock_ctx = _WindowsExclusiveFileLock(txt_path)
                lock_ctx.__enter__()
            except FileNotFoundError:
                logger.warning("加锁前文件已不存在，跳过：%s", txt_path)
                skipped.append({"path": str(txt_path), "reason": "file_missing"})
                return
            except OSError as exc:
                logger.exception("锁定文本文件失败 [file=%s, voice=%s]: %s", txt_path, voice_name, exc)
                rec = self._mark_failed(
                    file_key=file_key,
                    watch_dir=watch_dir,
                    txt_path=txt_path,
                    voice_name=voice_name,
                    mtime_ns=mtime_ns,
                    size=size,
                    error=f"锁定文本文件失败：{exc}",
                    error_type=type(exc).__name__,
                    char_count=0,
                )
                failed.append(rec)
                return

            try:
                # 1. Read & validate non-empty text
                try:
                    text = read_text_file(txt_path)
                except Exception as exc:
                    logger.exception("读取文本文件失败 [file=%s, voice=%s]: %s", txt_path, voice_name, exc)
                    rec = self._mark_failed(
                        file_key=file_key,
                        watch_dir=watch_dir,
                        txt_path=txt_path,
                        voice_name=voice_name,
                        mtime_ns=mtime_ns,
                        size=size,
                        error=f"读取文本失败：{exc}",
                        error_type=type(exc).__name__,
                        char_count=0,
                    )
                    failed.append(rec)
                    return

                # Preserve F02 rule: non-zero-byte whitespace-only files are marked failed
                if not text or not text.strip():
                    err_msg = "文本文件为空或仅包含空白字符，无法进行语音合成"
                    logger.error("空文本文件已跳过并标记失败 [file=%s, voice=%s]", txt_path, voice_name)
                    rec = self._mark_failed(
                        file_key=file_key,
                        watch_dir=watch_dir,
                        txt_path=txt_path,
                        voice_name=voice_name,
                        mtime_ns=mtime_ns,
                        size=size,
                        error=err_msg,
                        error_type="EmptyTextError",
                        char_count=0,
                    )
                    failed.append(rec)
                    return

                char_count = len(text.strip())
                if char_count > self.max_text_chars:
                    reason = f"文本字数({char_count})超过上限({self.max_text_chars})，已过滤"
                    logger.info(
                        "超长文本文件已过滤 [file=%s, voice=%s, chars=%d, limit=%d]",
                        txt_path,
                        voice_name,
                        char_count,
                        self.max_text_chars,
                    )
                    rec = self._mark_filtered(
                        file_key=file_key,
                        watch_dir=watch_dir,
                        txt_path=txt_path,
                        voice_name=voice_name,
                        mtime_ns=mtime_ns,
                        size=size,
                        char_count=char_count,
                        reason=reason,
                    )
                    filtered.append(rec)
                    return

                if output_dir is None:
                    err_msg = "未配置合法的输出目录 output_dir"
                    logger.error("输出目录未配置，无法合成 [file=%s, voice=%s]", txt_path, voice_name)
                    rec = self._mark_failed(
                        file_key=file_key,
                        watch_dir=watch_dir,
                        txt_path=txt_path,
                        voice_name=voice_name,
                        mtime_ns=mtime_ns,
                        size=size,
                        error=err_msg,
                        error_type="ValueError",
                        char_count=char_count,
                    )
                    failed.append(rec)
                    return

                # 2. Synthesize single file strictly serially while exclusive lock is held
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
                        watch_dir=watch_dir,
                        txt_path=txt_path,
                        voice_name=voice_name,
                        mtime_ns=mtime_ns,
                        size=size,
                        error=str(exc),
                        error_type=type(exc).__name__,
                        char_count=char_count,
                    )
                    failed.append(rec)
                    return
            finally:
                # 100% release OS handle before archiving/moving the source .txt
                lock_ctx.close()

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
                    watch_dir=watch_dir,
                    txt_path=txt_path,
                    voice_name=voice_name,
                    mtime_ns=mtime_ns,
                    size=size,
                    error=f"归档至 done/ 失败：{exc}",
                    error_type=type(exc).__name__,
                    char_count=char_count,
                )
                failed.append(rec)
                return

            self._record_completed(
                file_key=file_key,
                watch_dir=watch_dir,
                txt_path=txt_path,
                voice_name=voice_name,
                size=size,
                char_count=char_count,
                actual_wav=actual_wav,
                archived_path=archived_path,
            )
            processed.append(
                {
                    "status": "done",
                    "source_path": str(txt_path.resolve()),
                    "archived_path": str(archived_path.resolve()),
                    "output_wav": str(actual_wav.resolve()),
                    "voice": voice_name,
                }
            )
        finally:
            self._set_current_file(None)
