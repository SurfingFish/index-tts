"""Background scheduler with non-reentrant execution guard for batch TTS.

Supports both periodic polling mode (``use_event_watcher=False``) and Windows
native kernel event-driven directory watching (``use_event_watcher=True``).
"""

from __future__ import annotations

import logging
import math
import threading
import time
from datetime import datetime
from typing import Any, Dict, List, Optional, Set

from indextts.app_services.batch_watcher import WindowsDirectoryWatcher


logger = logging.getLogger(__name__)


def _parse_positive_interval(raw_value: Any) -> Optional[float]:
    """Parse a strictly positive finite interval in seconds, or return None if invalid."""
    if isinstance(raw_value, bool):
        return None
    try:
        val = float(raw_value)
    except (TypeError, ValueError):
        return None
    if math.isnan(val) or math.isinf(val) or val <= 0:
        return None
    return val


class BatchTtsScheduler:
    """Triggers batch TTS scans via polling or Windows kernel events with strict non-reentrant locking."""

    def __init__(
        self,
        config_manager: Any,
        scanner: Any,
        use_event_watcher: bool = False,
        debounce_sec: float = 0.3,
    ) -> None:
        if config_manager is None or not callable(getattr(config_manager, "get_scheduler_config", None)):
            raise ValueError("config_manager 必须提供 get_scheduler_config() 方法")
        if scanner is None or not callable(getattr(scanner, "scan_once", None)):
            raise ValueError("scanner 必须提供 scan_once() 方法")
        if isinstance(debounce_sec, bool):
            raise ValueError("debounce_sec 必须为非负数值")
        debounce_val = float(debounce_sec)
        if math.isnan(debounce_val) or math.isinf(debounce_val) or debounce_val < 0:
            raise ValueError("debounce_sec 必须为非负数值")

        self.config_manager = config_manager
        self.scanner = scanner
        self._use_event_watcher: bool = bool(use_event_watcher)
        self._debounce_sec: float = debounce_val

        self._lifecycle_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._exec_lock = threading.Lock()
        self._stop_event = threading.Event()

        self._running: bool = False
        self._interval_sec: float = 10.0
        self._ticker_thread: Optional[threading.Thread] = None
        self._watcher: Optional[WindowsDirectoryWatcher] = None
        self._closed_watch_events: int = 0
        self._pending_rescan: bool = False
        self._worker_threads: Set[threading.Thread] = set()

        self._total_runs: int = 0
        self._skipped_overlaps: int = 0
        self._last_error: Optional[str] = None
        self._last_run_at: Optional[str] = None

    def _get_watch_directories(self) -> List[str]:
        getter = getattr(self.config_manager, "get_watch_rules", None)
        if not callable(getter):
            return []
        try:
            rules = getter() or {}
            if isinstance(rules, dict):
                return list(rules.keys())
        except Exception as exc:
            logger.warning("读取监听目录规则失败: %s", exc)
        return []

    def start(self) -> bool:
        """Start the background scheduler according to config_manager settings.

        Returns:
            True if started or already running; False if disabled or misconfigured.
        """
        with self._lifecycle_lock:
            with self._state_lock:
                if self._use_event_watcher:
                    if self._running and self._watcher is not None and self._watcher.is_running():
                        return True
                else:
                    if self._running and self._ticker_thread is not None and self._ticker_thread.is_alive():
                        return True

            cfg = self.config_manager.get_scheduler_config() or {}
            enabled = bool(cfg.get("enabled", False))
            interval_sec = _parse_positive_interval(cfg.get("interval_sec"))

            if self._use_event_watcher:
                if not enabled:
                    logger.info("后台事件驱动调度器未启动（enabled=%s）", enabled)
                    return False

                self._stop_event.clear()
                watch_dirs = self._get_watch_directories()
                watcher = WindowsDirectoryWatcher(
                    directories=watch_dirs,
                    on_change=self._on_watch_event,
                    debounce_sec=self._debounce_sec,
                )
                watcher.start()

                with self._state_lock:
                    if interval_sec is not None:
                        self._interval_sec = interval_sec
                    self._watcher = watcher
                    self._pending_rescan = False
                    self._running = True

                # Execute exactly one startup scan for pre-existing .txt files;
                # subsequent scans are triggered purely by OS directory events.
                self.trigger_once_nonblocking()
                logger.info(
                    "后台批量调度器已启动（模式=event_driven，监听目录=%d，防抖=%.2fs）",
                    watcher.get_watched_count(),
                    self._debounce_sec,
                )
                return True

            if not enabled or interval_sec is None:
                logger.info(
                    "后台批量调度器未启动（enabled=%s, interval_sec=%s）",
                    enabled,
                    cfg.get("interval_sec"),
                )
                return False

            self._stop_event.clear()
            ticker = threading.Thread(
                target=self._ticker_loop,
                name="BatchTtsScheduler-Ticker",
                daemon=True,
            )
            with self._state_lock:
                self._interval_sec = interval_sec
                self._pending_rescan = False
                self._running = True
                self._ticker_thread = ticker
                try:
                    ticker.start()
                except Exception:
                    self._running = False
                    self._ticker_thread = None
                    raise

            logger.info("后台批量调度器已启动（模式=polling，interval_sec=%s）", interval_sec)
            return True

    def reload_watchers(self) -> int:
        """Hot-reload watched directory handles while running in event-driven mode."""
        if not self._use_event_watcher:
            return 0
        with self._lifecycle_lock:
            with self._state_lock:
                watcher = self._watcher
                running = self._running
            if not running or watcher is None or not watcher.is_running():
                return 0
            watch_dirs = self._get_watch_directories()
            return watcher.update_directories(watch_dirs)

    def _on_watch_event(self) -> None:
        if self._stop_event.is_set():
            return
        dispatched = self.trigger_once_nonblocking()
        if not dispatched:
            with self._state_lock:
                if self._running and not self._stop_event.is_set():
                    self._pending_rescan = True

    def trigger_once_nonblocking(self) -> bool:
        """Trigger a single scan pass if no scan is currently running.

        Uses a non-blocking mutex so overlapping triggers are skipped immediately
        without concurrent re-entry into scanner.scan_once().

        Returns:
            True if a new scan run was dispatched; False if busy and skipped.
        """
        with self._state_lock:
            if not self._exec_lock.acquire(blocking=False):
                self._skipped_overlaps += 1
                logger.debug(
                    "上一批批量扫描仍在执行中，跳过本次触发（累计跳过=%d）",
                    self._skipped_overlaps,
                )
                return False

            self._worker_threads = {t for t in self._worker_threads if t.is_alive()}
            worker = threading.Thread(
                target=self._run_scan_worker,
                name="BatchTtsScheduler-Worker",
                daemon=True,
            )
            self._worker_threads.add(worker)
            try:
                worker.start()
            except Exception as exc:
                self._worker_threads.discard(worker)
                self._last_error = f"{type(exc).__name__}: {exc}"
                self._exec_lock.release()
                raise
            self._total_runs += 1

        return True

    def stop(self, timeout: float = 5.0) -> bool:
        """Signal the scheduler to stop and wait for all internal threads to exit cleanly.

        Returns:
            True if all internal threads have completely exited within timeout; False otherwise.
        """
        if isinstance(timeout, bool):
            raise ValueError("timeout 必须为非负数值")
        timeout_val = float(timeout)
        if math.isnan(timeout_val) or timeout_val < 0:
            raise ValueError("timeout 必须为非负数值")

        deadline = time.monotonic() + timeout_val

        with self._lifecycle_lock:
            self._stop_event.set()
            with self._state_lock:
                self._pending_rescan = False
                ticker = self._ticker_thread
                watcher = self._watcher

            # 1. Stop event watcher first (if active) so no further event callbacks fire.
            watcher_stopped = True
            if watcher is not None:
                remaining = max(0.0, deadline - time.monotonic())
                watcher_stopped = watcher.stop(timeout=remaining)

            # 2. Stop the periodic ticker thread (if active) so no further periodic triggers occur.
            if ticker is not None and ticker is not threading.current_thread():
                remaining = max(0.0, deadline - time.monotonic())
                ticker.join(timeout=remaining)

            # 3. Wait for all in-flight scan worker threads to finish cleanly.
            with self._state_lock:
                workers = list(self._worker_threads)

            for worker in workers:
                if worker is threading.current_thread():
                    continue
                if not worker.is_alive():
                    continue
                remaining = max(0.0, deadline - time.monotonic())
                worker.join(timeout=remaining)

            with self._state_lock:
                ticker_alive = self._ticker_thread is not None and self._ticker_thread.is_alive()
                watcher_alive = self._watcher is not None and (
                    not watcher_stopped or self._watcher.is_running()
                )
                if not ticker_alive and not watcher_alive:
                    self._running = False
                    self._ticker_thread = None
                    if self._watcher is not None:
                        self._closed_watch_events += self._watcher.get_event_count()
                        self._watcher = None

                self._worker_threads = {t for t in self._worker_threads if t.is_alive()}
                workers_alive = bool(self._worker_threads)

            fully_stopped = not ticker_alive and not watcher_alive and not workers_alive
            if fully_stopped:
                logger.info("后台批量调度器已安全停止")
            else:
                logger.warning(
                    "后台批量调度器停止超时（ticker_alive=%s, watcher_alive=%s, workers_alive=%s）",
                    ticker_alive,
                    watcher_alive,
                    workers_alive,
                )
            return fully_stopped

    def get_status(self) -> Dict[str, Any]:
        """Return a thread-safe snapshot of the scheduler runtime status."""
        with self._state_lock:
            if self._use_event_watcher:
                watcher = self._watcher
                is_running = bool(
                    self._running and watcher is not None and watcher.is_running()
                )
                events_cnt = self._closed_watch_events + (
                    watcher.get_event_count() if watcher is not None else 0
                )
                watched_dirs_count = (
                    watcher.get_watched_count()
                    if (watcher is not None and is_running)
                    else 0
                )
                mode = "event_driven"
            else:
                ticker_alive = (
                    self._ticker_thread is not None and self._ticker_thread.is_alive()
                )
                is_running = bool(self._running and ticker_alive)
                events_cnt = 0
                watched_dirs_count = 0
                mode = "polling"

            return {
                "running": is_running,
                "busy": self._exec_lock.locked(),
                "mode": mode,
                "total_runs": self._total_runs,
                "skipped_overlaps": self._skipped_overlaps,
                "watch_events_received": events_cnt,
                "watched_dirs_count": watched_dirs_count,
                "last_error": self._last_error,
                "last_run_at": self._last_run_at,
            }

    def _get_effective_interval(self) -> float:
        try:
            cfg = self.config_manager.get_scheduler_config() or {}
            parsed = _parse_positive_interval(cfg.get("interval_sec"))
            if parsed is not None:
                with self._state_lock:
                    self._interval_sec = parsed
                return parsed
        except Exception as exc:
            logger.warning("读取调度间隔配置失败，沿用上次有效间隔: %s", exc)
        with self._state_lock:
            return self._interval_sec

    def _ticker_loop(self) -> None:
        try:
            while not self._stop_event.is_set():
                self.trigger_once_nonblocking()
                interval = self._get_effective_interval()
                if self._stop_event.wait(timeout=interval):
                    break
        except Exception as exc:
            logger.exception("后台批量调度器定时线程异常退出: %s", exc)
            with self._state_lock:
                self._last_error = f"{type(exc).__name__}: {exc}"
        finally:
            with self._state_lock:
                if self._ticker_thread is threading.current_thread():
                    self._running = False

    def _run_scan_worker(self) -> None:
        error_msg: Optional[str] = None
        should_rescan = False
        try:
            self.scanner.scan_once()
        except Exception as exc:
            error_msg = f"{type(exc).__name__}: {exc}"
            logger.exception("后台定时批量扫描执行异常: %s", exc)
        finally:
            finished_at = datetime.now().isoformat(timespec="seconds")
            with self._state_lock:
                self._last_error = error_msg
                self._last_run_at = finished_at
                if (
                    self._pending_rescan
                    and self._running
                    and not self._stop_event.is_set()
                ):
                    self._pending_rescan = False
                    should_rescan = True
                self._exec_lock.release()

        if should_rescan:
            self.trigger_once_nonblocking()
