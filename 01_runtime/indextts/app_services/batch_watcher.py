"""Windows native ReadDirectoryChangesW kernel event-driven directory watcher.

Uses pure Python standard library ``ctypes`` bindings to ``kernel32.dll`` with
asynchronous overlapped I/O (``CreateFileW`` + ``ReadDirectoryChangesW`` +
``CreateEventW`` + ``WaitForMultipleObjects`` + ``CancelIoEx``) so watched
directories incur zero polling overhead when idle and shut down cleanly without
leaking OS handles or background threads.
"""

from __future__ import annotations

import ctypes
import logging
import math
import os
import struct
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

logger = logging.getLogger(__name__)

# Win32 CreateFileW / ReadDirectoryChangesW constants
FILE_LIST_DIRECTORY = 0x00000001
FILE_SHARE_READ = 0x00000001
FILE_SHARE_WRITE = 0x00000002
FILE_SHARE_DELETE = 0x00000004
FILE_SHARE_ALL = FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE
OPEN_EXISTING = 3
FILE_FLAG_BACKUP_SEMANTICS = 0x02000000
FILE_FLAG_OVERLAPPED = 0x40000000

FILE_NOTIFY_CHANGE_FILE_NAME = 0x00000001
FILE_NOTIFY_CHANGE_SIZE = 0x00000008
FILE_NOTIFY_CHANGE_LAST_WRITE = 0x00000010
WATCH_NOTIFY_FILTER = (
    FILE_NOTIFY_CHANGE_FILE_NAME
    | FILE_NOTIFY_CHANGE_LAST_WRITE
    | FILE_NOTIFY_CHANGE_SIZE
)

FILE_ACTION_ADDED = 0x00000001
FILE_ACTION_REMOVED = 0x00000002
FILE_ACTION_MODIFIED = 0x00000003
FILE_ACTION_RENAMED_OLD_NAME = 0x00000004
FILE_ACTION_RENAMED_NEW_NAME = 0x00000005

_RELEVANT_TXT_ACTIONS = frozenset(
    {
        FILE_ACTION_ADDED,
        FILE_ACTION_MODIFIED,
        FILE_ACTION_RENAMED_NEW_NAME,
    }
)

WAIT_OBJECT_0 = 0x00000000
WAIT_TIMEOUT = 0x00000102
WAIT_FAILED = 0xFFFFFFFF
INFINITE = 0xFFFFFFFF

ERROR_OPERATION_ABORTED = 995
ERROR_IO_PENDING = 997
ERROR_NOTIFY_ENUM_DIR = 1022

DEFAULT_BUFFER_SIZE = 32768


if os.name == "nt":
    from ctypes import wintypes

    INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value
    _ULONG_PTR = ctypes.c_size_t

    class _OVERLAPPED_OFFSET(ctypes.Structure):
        _fields_ = [
            ("Offset", wintypes.DWORD),
            ("OffsetHigh", wintypes.DWORD),
        ]

    class _OVERLAPPED_UNION(ctypes.Union):
        _fields_ = [
            ("u", _OVERLAPPED_OFFSET),
            ("Pointer", ctypes.c_void_p),
        ]

    class OVERLAPPED(ctypes.Structure):
        _anonymous_ = ("_u",)
        _fields_ = [
            ("Internal", _ULONG_PTR),
            ("InternalHigh", _ULONG_PTR),
            ("_u", _OVERLAPPED_UNION),
            ("hEvent", wintypes.HANDLE),
        ]

    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

    _CreateFileW = _kernel32.CreateFileW
    _CreateFileW.argtypes = [
        wintypes.LPCWSTR,
        wintypes.DWORD,
        wintypes.DWORD,
        ctypes.c_void_p,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.HANDLE,
    ]
    _CreateFileW.restype = wintypes.HANDLE

    _CreateEventW = _kernel32.CreateEventW
    _CreateEventW.argtypes = [
        ctypes.c_void_p,
        wintypes.BOOL,
        wintypes.BOOL,
        wintypes.LPCWSTR,
    ]
    _CreateEventW.restype = wintypes.HANDLE

    _SetEvent = _kernel32.SetEvent
    _SetEvent.argtypes = [wintypes.HANDLE]
    _SetEvent.restype = wintypes.BOOL

    _ResetEvent = _kernel32.ResetEvent
    _ResetEvent.argtypes = [wintypes.HANDLE]
    _ResetEvent.restype = wintypes.BOOL

    _WaitForMultipleObjects = _kernel32.WaitForMultipleObjects
    _WaitForMultipleObjects.argtypes = [
        wintypes.DWORD,
        ctypes.POINTER(wintypes.HANDLE),
        wintypes.BOOL,
        wintypes.DWORD,
    ]
    _WaitForMultipleObjects.restype = wintypes.DWORD

    _ReadDirectoryChangesW = _kernel32.ReadDirectoryChangesW
    _ReadDirectoryChangesW.argtypes = [
        wintypes.HANDLE,
        ctypes.c_void_p,
        wintypes.DWORD,
        wintypes.BOOL,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD),
        ctypes.POINTER(OVERLAPPED),
        ctypes.c_void_p,
    ]
    _ReadDirectoryChangesW.restype = wintypes.BOOL

    _GetOverlappedResult = _kernel32.GetOverlappedResult
    _GetOverlappedResult.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(OVERLAPPED),
        ctypes.POINTER(wintypes.DWORD),
        wintypes.BOOL,
    ]
    _GetOverlappedResult.restype = wintypes.BOOL

    _CancelIoEx = _kernel32.CancelIoEx
    _CancelIoEx.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(OVERLAPPED),
    ]
    _CancelIoEx.restype = wintypes.BOOL

    _CloseHandle = _kernel32.CloseHandle
    _CloseHandle.argtypes = [wintypes.HANDLE]
    _CloseHandle.restype = wintypes.BOOL
else:  # pragma: no cover - non-Windows guard
    INVALID_HANDLE_VALUE = -1
    OVERLAPPED = None
    _kernel32 = None
    _CreateFileW = None
    _CreateEventW = None
    _SetEvent = None
    _ResetEvent = None
    _WaitForMultipleObjects = None
    _ReadDirectoryChangesW = None
    _GetOverlappedResult = None
    _CancelIoEx = None
    _CloseHandle = None


def _is_valid_handle(handle: Any) -> bool:
    return handle is not None and handle != 0 and handle != INVALID_HANDLE_VALUE


def _safe_close_handle(handle: Any) -> None:
    if _is_valid_handle(handle) and _CloseHandle is not None:
        try:
            _CloseHandle(handle)
        except Exception:
            logger.exception("关闭 Windows 内核句柄失败")


def _parse_notify_buffer(raw: bytes, length: int) -> List[Tuple[int, str]]:
    """Decode one or more packed FILE_NOTIFY_INFORMATION structs from raw bytes."""
    events: List[Tuple[int, str]] = []
    limit = min(int(length), len(raw))
    if limit < 12:
        return events

    offset = 0
    while offset + 12 <= limit:
        next_entry_offset, action, file_name_len = struct.unpack_from("<III", raw, offset)
        name_start = offset + 12
        name_end = min(name_start + file_name_len, limit)
        if name_end > name_start:
            even_len = (name_end - name_start) & ~1
            filename = raw[name_start : name_start + even_len].decode(
                "utf-16-le",
                errors="ignore",
            )
        else:
            filename = ""
        events.append((action, filename))
        if next_entry_offset == 0:
            break
        offset += next_entry_offset
    return events


def _is_relevant_txt_event(action: int, filename: str) -> bool:
    """Return True only for top-level .txt add/modify/rename-new events (never done/)."""
    if action not in _RELEVANT_TXT_ACTIONS:
        return False
    if not filename:
        return False
    # Ignore any nested path (including done/...) even as defense-in-depth with bWatchSubtree=False
    if "\\" in filename or "/" in filename:
        return False
    lowered = filename.lower()
    if lowered == "done":
        return False
    return lowered.endswith(".txt")


def _normalize_watch_dirs(directories: Iterable[str | Path]) -> Dict[str, Path]:
    """Resolve and deduplicate existing watch directories keyed by OS-normalized case."""
    normalized: Dict[str, Path] = {}
    for raw in directories:
        if raw is None:
            continue
        text = str(raw).strip()
        if not text:
            continue
        try:
            resolved = Path(text).expanduser().resolve()
        except Exception as exc:
            logger.warning("忽略非法监听目录路径 (%s): %s", raw, exc)
            continue
        if not resolved.exists() or not resolved.is_dir():
            logger.warning("监听目录不存在或不是目录，暂跳过内核监听：%s", resolved)
            continue
        key = os.path.normcase(str(resolved))
        normalized[key] = resolved
    return normalized


class _DirectoryWatchWorker:
    """Single-directory overlapped ReadDirectoryChangesW background worker."""

    def __init__(
        self,
        directory: Path,
        on_txt_event: Callable[[Path, int, str], None],
        buffer_size: int = DEFAULT_BUFFER_SIZE,
    ) -> None:
        self.directory = directory
        self._on_txt_event = on_txt_event
        self._buffer_size = max(4096, int(buffer_size))

        self._handle_lock = threading.Lock()
        self._stop_flag = threading.Event()
        self._ready_event = threading.Event()

        self._dir_handle: Any = None
        self._io_event: Any = None
        self._stop_event: Any = None
        self._thread: Optional[threading.Thread] = None

    def is_alive(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> bool:
        if os.name != "nt" or _CreateFileW is None:
            raise RuntimeError("WindowsDirectoryWatcher 仅支持 Windows 平台")

        dir_handle = _CreateFileW(
            str(self.directory),
            FILE_LIST_DIRECTORY,
            FILE_SHARE_ALL,
            None,
            OPEN_EXISTING,
            FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OVERLAPPED,
            None,
        )
        if not _is_valid_handle(dir_handle):
            err = ctypes.get_last_error()
            logger.warning("打开监听目录句柄失败 (%s, winerr=%d)", self.directory, err)
            return False

        io_event = _CreateEventW(None, True, False, None)
        if not _is_valid_handle(io_event):
            err = ctypes.get_last_error()
            _safe_close_handle(dir_handle)
            logger.warning("创建目录监听 I/O 事件句柄失败 (%s, winerr=%d)", self.directory, err)
            return False

        stop_event = _CreateEventW(None, True, False, None)
        if not _is_valid_handle(stop_event):
            err = ctypes.get_last_error()
            _safe_close_handle(io_event)
            _safe_close_handle(dir_handle)
            logger.warning("创建目录监听停止事件句柄失败 (%s, winerr=%d)", self.directory, err)
            return False

        with self._handle_lock:
            self._dir_handle = dir_handle
            self._io_event = io_event
            self._stop_event = stop_event

        self._stop_flag.clear()
        self._ready_event.clear()

        thread = threading.Thread(
            target=self._watch_loop,
            name=f"WinDirWatch-{self.directory.name[:24]}",
            daemon=True,
        )
        self._thread = thread
        try:
            thread.start()
        except Exception:
            self._close_handles_locked_safe()
            self._thread = None
            raise

        # Wait briefly until the first ReadDirectoryChangesW IRP is armed in the kernel
        self._ready_event.wait(timeout=1.0)
        return True

    def request_stop(self) -> None:
        self._stop_flag.set()
        with self._handle_lock:
            if _is_valid_handle(self._stop_event) and _SetEvent is not None:
                _SetEvent(self._stop_event)
            if _is_valid_handle(self._dir_handle) and _CancelIoEx is not None:
                _CancelIoEx(self._dir_handle, None)

    def join(self, timeout: float = 3.0) -> bool:
        thread = self._thread
        if thread is None or thread is threading.current_thread():
            return True
        if thread.is_alive():
            thread.join(timeout=max(0.0, float(timeout)))
        return not thread.is_alive()

    def _close_handles_locked_safe(self) -> None:
        with self._handle_lock:
            dir_handle = self._dir_handle
            io_event = self._io_event
            stop_event = self._stop_event
            self._dir_handle = None
            self._io_event = None
            self._stop_event = None

        _safe_close_handle(dir_handle)
        _safe_close_handle(io_event)
        _safe_close_handle(stop_event)

    def _watch_loop(self) -> None:
        with self._handle_lock:
            dir_handle = self._dir_handle
            io_event = self._io_event
            stop_event = self._stop_event

        if not (
            _is_valid_handle(dir_handle)
            and _is_valid_handle(io_event)
            and _is_valid_handle(stop_event)
        ):
            self._ready_event.set()
            self._close_handles_locked_safe()
            return

        buf = ctypes.create_string_buffer(self._buffer_size)
        overlapped = OVERLAPPED()
        overlapped.hEvent = io_event
        bytes_returned = wintypes.DWORD(0)
        wait_handles = (wintypes.HANDLE * 2)(stop_event, io_event)
        io_pending = False

        try:
            while not self._stop_flag.is_set():
                _ResetEvent(io_event)
                overlapped.Internal = 0
                overlapped.InternalHigh = 0
                overlapped.Pointer = None
                overlapped.hEvent = io_event
                bytes_returned.value = 0

                ok = _ReadDirectoryChangesW(
                    dir_handle,
                    buf,
                    self._buffer_size,
                    False,  # bWatchSubtree=False: watch top-level directory only
                    WATCH_NOTIFY_FILTER,
                    ctypes.byref(bytes_returned),
                    ctypes.byref(overlapped),
                    None,
                )
                if not ok:
                    err = ctypes.get_last_error()
                    if err == ERROR_IO_PENDING:
                        io_pending = True
                    elif err == ERROR_OPERATION_ABORTED or self._stop_flag.is_set():
                        break
                    else:
                        logger.warning(
                            "ReadDirectoryChangesW 调用失败 (%s, winerr=%d)",
                            self.directory,
                            err,
                        )
                        break
                else:
                    io_pending = True

                if not self._ready_event.is_set():
                    self._ready_event.set()

                wait_rc = _WaitForMultipleObjects(2, wait_handles, False, INFINITE)
                if wait_rc == WAIT_OBJECT_0:
                    # stop_event signaled
                    break
                if wait_rc == WAIT_OBJECT_0 + 1:
                    transferred = wintypes.DWORD(0)
                    got = _GetOverlappedResult(
                        dir_handle,
                        ctypes.byref(overlapped),
                        ctypes.byref(transferred),
                        False,
                    )
                    io_pending = False
                    if not got:
                        err = ctypes.get_last_error()
                        if err == ERROR_OPERATION_ABORTED or self._stop_flag.is_set():
                            break
                        if err == ERROR_NOTIFY_ENUM_DIR:
                            logger.warning(
                                "目录监听内核缓冲区溢出，将触发一次安全兜底回调：%s",
                                self.directory,
                            )
                            self._on_txt_event(self.directory, FILE_ACTION_MODIFIED, "*.txt")
                            continue
                        logger.warning(
                            "GetOverlappedResult 失败 (%s, winerr=%d)",
                            self.directory,
                            err,
                        )
                        break

                    nbytes = int(transferred.value)
                    if nbytes > 0:
                        events = _parse_notify_buffer(buf.raw, nbytes)
                        for action, filename in events:
                            if _is_relevant_txt_event(action, filename):
                                try:
                                    self._on_txt_event(self.directory, action, filename)
                                except Exception:
                                    logger.exception(
                                        "处理目录事件回调异常 (%s / %s)",
                                        self.directory,
                                        filename,
                                    )
                    else:
                        # 0 bytes transferred on ReadDirectoryChangesW indicates buffer overflow
                        logger.debug("ReadDirectoryChangesW 返回 0 字节（缓冲区可能溢出）：%s", self.directory)
                        self._on_txt_event(self.directory, FILE_ACTION_MODIFIED, "*.txt")
                else:
                    err = ctypes.get_last_error()
                    logger.warning(
                        "WaitForMultipleObjects 异常返回 (rc=%s, winerr=%d, dir=%s)",
                        wait_rc,
                        err,
                        self.directory,
                    )
                    break
        except Exception:
            logger.exception("Windows 目录监听线程异常退出 (%s)", self.directory)
        finally:
            self._ready_event.set()
            if io_pending and _is_valid_handle(dir_handle):
                # Cancel and drain the pending overlapped IRP BEFORE buf/overlapped are freed
                _CancelIoEx(dir_handle, ctypes.byref(overlapped))
                dummy = wintypes.DWORD(0)
                _GetOverlappedResult(
                    dir_handle,
                    ctypes.byref(overlapped),
                    ctypes.byref(dummy),
                    True,
                )
            self._close_handles_locked_safe()


class WindowsDirectoryWatcher:
    """Multi-directory Windows kernel event-driven watcher with debounce and hot reload."""

    def __init__(
        self,
        directories: Iterable[str | Path] = (),
        on_change: Optional[Callable[[], Any]] = None,
        debounce_sec: float = 0.3,
    ) -> None:
        if isinstance(debounce_sec, bool):
            raise ValueError("debounce_sec 必须为非负数值")
        debounce_val = float(debounce_sec)
        if math.isnan(debounce_val) or math.isinf(debounce_val) or debounce_val < 0:
            raise ValueError("debounce_sec 必须为非负数值")

        self._on_change = on_change
        self._debounce_sec = debounce_val

        self._lifecycle_lock = threading.Lock()
        self._state_lock = threading.Lock()

        self._desired_dirs: Dict[str, Path] = _normalize_watch_dirs(directories)
        self._workers: Dict[str, _DirectoryWatchWorker] = {}
        self._running: bool = False
        self._stopping: bool = False
        self._events_received: int = 0
        self._debounce_timer: Optional[threading.Timer] = None

    @property
    def events_received(self) -> int:
        with self._state_lock:
            return self._events_received

    def get_event_count(self) -> int:
        with self._state_lock:
            return self._events_received

    def is_running(self) -> bool:
        with self._state_lock:
            return self._running and not self._stopping

    def get_watched_directories(self) -> List[str]:
        with self._state_lock:
            return [
                str(worker.directory)
                for worker in self._workers.values()
                if worker.is_alive()
            ]

    def get_watched_count(self) -> int:
        with self._state_lock:
            return sum(1 for worker in self._workers.values() if worker.is_alive())

    def start(self) -> bool:
        """Start kernel event listeners for all configured directories."""
        if os.name != "nt":
            raise RuntimeError("WindowsDirectoryWatcher 仅支持 Windows 平台")

        with self._lifecycle_lock:
            with self._state_lock:
                if self._running and not self._stopping:
                    return True
                self._stopping = False
                self._running = True
                desired = dict(self._desired_dirs)

            started_workers: Dict[str, _DirectoryWatchWorker] = {}
            for key, dir_path in desired.items():
                worker = _DirectoryWatchWorker(
                    directory=dir_path,
                    on_txt_event=self._handle_txt_event,
                )
                if worker.start():
                    started_workers[key] = worker

            with self._state_lock:
                self._workers = started_workers

            logger.info(
                "Windows 内核目录监听已启动（监听目录数=%d，防抖=%.2fs）",
                len(started_workers),
                self._debounce_sec,
            )
            return True

    def update_directories(self, directories: Iterable[str | Path]) -> int:
        """Hot-update watched directories without restarting unaffected listeners."""
        desired = _normalize_watch_dirs(directories)
        with self._lifecycle_lock:
            with self._state_lock:
                self._desired_dirs = dict(desired)
                if not self._running or self._stopping:
                    return 0
                current_workers = dict(self._workers)

            removed_keys = [k for k in current_workers if k not in desired]
            removed_workers: List[_DirectoryWatchWorker] = []
            for key in removed_keys:
                worker = current_workers.pop(key)
                worker.request_stop()
                removed_workers.append(worker)

            for worker in removed_workers:
                worker.join(timeout=2.0)

            for key, dir_path in desired.items():
                existing = current_workers.get(key)
                if existing is not None and existing.is_alive():
                    continue
                if existing is not None:
                    existing.request_stop()
                    existing.join(timeout=1.0)
                worker = _DirectoryWatchWorker(
                    directory=dir_path,
                    on_txt_event=self._handle_txt_event,
                )
                if worker.start():
                    current_workers[key] = worker
                else:
                    current_workers.pop(key, None)

            with self._state_lock:
                if self._running and not self._stopping:
                    self._workers = current_workers
                    active_count = len(self._workers)
                else:
                    # Stop raced with update; tear down newly started workers
                    for worker in current_workers.values():
                        worker.request_stop()
                    for worker in current_workers.values():
                        worker.join(timeout=1.0)
                    self._workers = {}
                    active_count = 0

            logger.info("已热更新 Windows 内核监听目录列表（活跃监听数=%d）", active_count)
            return active_count

    def stop(self, timeout: float = 3.0) -> bool:
        """Signal all directory listeners to exit via stop_event + CancelIoEx and release handles."""
        if isinstance(timeout, bool):
            raise ValueError("timeout 必须为非负数值")
        timeout_val = float(timeout)
        if math.isnan(timeout_val) or timeout_val < 0:
            raise ValueError("timeout 必须为非负数值")

        deadline = time.monotonic() + timeout_val

        with self._lifecycle_lock:
            with self._state_lock:
                self._stopping = True
                self._running = False
                timer = self._debounce_timer
                self._debounce_timer = None
                workers = list(self._workers.values())
                self._workers = {}

            if timer is not None:
                timer.cancel()

            for worker in workers:
                worker.request_stop()

            all_stopped = True
            for worker in workers:
                remaining = max(0.0, deadline - time.monotonic())
                if not worker.join(timeout=remaining):
                    all_stopped = False

            if (
                timer is not None
                and timer is not threading.current_thread()
                and timer.is_alive()
            ):
                remaining = max(0.0, deadline - time.monotonic())
                timer.join(timeout=remaining)
                if timer.is_alive():
                    all_stopped = False

            if all_stopped:
                logger.info("Windows 内核目录监听已全部安全停止并释放句柄")
            else:
                logger.warning("Windows 内核目录监听停止超时（timeout=%.2fs）", timeout_val)
            return all_stopped

    def _handle_txt_event(self, directory: Path, action: int, filename: str) -> None:
        with self._state_lock:
            if not self._running or self._stopping:
                return
            self._events_received += 1
            prev_timer = self._debounce_timer
            if prev_timer is not None:
                prev_timer.cancel()
            timer = threading.Timer(self._debounce_sec, self._fire_debounced_callback)
            timer.daemon = True
            timer.name = "WinDirWatch-Debounce"
            self._debounce_timer = timer
            timer.start()

        logger.debug(
            "捕获顶层 .txt 目录变动事件 [dir=%s, action=%d, file=%s]",
            directory,
            action,
            filename,
        )

    def _fire_debounced_callback(self) -> None:
        with self._state_lock:
            if not self._running or self._stopping:
                return
            if self._debounce_timer is threading.current_thread():
                self._debounce_timer = None
            cb = self._on_change

        if cb is not None:
            try:
                cb()
            except Exception:
                logger.exception("目录监听防抖回调执行异常")
