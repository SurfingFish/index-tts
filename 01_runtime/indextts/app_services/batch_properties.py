"""Persistent application.properties configuration manager for batch TTS."""

from __future__ import annotations

import math
import os
import re
import tempfile
import threading
from pathlib import Path
from typing import Any, Dict, Iterable, List, Set, Tuple

from indextts.app_services.config_manager import _default_data_base


DEFAULT_PROPERTIES_FILE = _default_data_base() / "data" / "application.properties"

KEY_SCHEDULER_ENABLED = "batch.scheduler.enabled"
KEY_SCHEDULER_INTERVAL_SEC = "batch.scheduler.interval_sec"
KEY_SCHEDULER_OUTPUT_DIR = "batch.scheduler.output_dir"
KEY_SCHEDULER_SPEECH_SPEED = "batch.scheduler.speech_speed"

SPEECH_SPEED_PRESETS: Dict[str, Dict[str, Any]] = {
    "comfortable": {
        "factor": 0.88,
        "label": "听着能跟上的速度（舒缓原生克隆，零后处理杂音）",
    },
    "normal": {
        "factor": 1.00,
        "label": "正常倍速（原速直出）",
    },
    "slightly_fast": {
        "factor": 1.10,
        "label": "稍快的速度（轻快原生克隆，零后处理杂音）",
    },
}
DEFAULT_SPEECH_SPEED = "normal"

_WATCH_RULE_KEY_RE = re.compile(r"^batch\.watch\.([^.]+)\.(dir|voice)$")


def _escape_prop_key(key: str) -> str:
    """Escape a key according to standard Java .properties rules (UTF-8)."""
    out: List[str] = []
    for ch in key:
        if ch == "\\":
            out.append("\\\\")
        elif ch == "\n":
            out.append("\\n")
        elif ch == "\r":
            out.append("\\r")
        elif ch == "\t":
            out.append("\\t")
        elif ch in ("=", ":", " ", "#", "!"):
            out.append("\\" + ch)
        else:
            out.append(ch)
    return "".join(out)


def _escape_prop_value(value: str) -> str:
    """Escape a value according to standard Java .properties rules (UTF-8)."""
    out: List[str] = []
    leading = True
    for ch in value:
        if ch == " " and leading:
            out.append("\\ ")
            continue
        leading = False
        if ch == "\\":
            out.append("\\\\")
        elif ch == "\n":
            out.append("\\n")
        elif ch == "\r":
            out.append("\\r")
        elif ch == "\t":
            out.append("\\t")
        else:
            out.append(ch)
    return "".join(out)


def _unescape_prop_text(text: str) -> str:
    """Unescape standard .properties escape sequences."""
    out: List[str] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == "\\" and i + 1 < n:
            nxt = text[i + 1]
            if nxt == "n":
                out.append("\n")
                i += 2
            elif nxt == "r":
                out.append("\r")
                i += 2
            elif nxt == "t":
                out.append("\t")
                i += 2
            elif nxt == "f":
                out.append("\f")
                i += 2
            elif nxt == "u" and i + 6 <= n:
                hex_part = text[i + 2 : i + 6]
                try:
                    out.append(chr(int(hex_part, 16)))
                    i += 6
                    continue
                except ValueError:
                    out.append(nxt)
                    i += 2
            else:
                out.append(nxt)
                i += 2
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def _has_odd_trailing_backslashes(line: str) -> bool:
    count = 0
    i = len(line) - 1
    while i >= 0 and line[i] == "\\":
        count += 1
        i -= 1
    return (count % 2) == 1


def parse_properties(raw: str) -> Dict[str, str]:
    """Parse a UTF-8 .properties string into an ordered key-value dict."""
    if raw.startswith("\ufeff"):
        raw = raw[1:]

    logical_lines: List[str] = []
    buf = ""
    continuing = False

    for line in raw.splitlines():
        if not continuing:
            stripped = line.lstrip(" \t\f")
            if not stripped or stripped.startswith("#") or stripped.startswith("!"):
                continue
            buf = stripped
        else:
            buf += line.lstrip(" \t\f")

        if _has_odd_trailing_backslashes(buf):
            buf = buf[:-1]
            continuing = True
        else:
            logical_lines.append(buf)
            buf = ""
            continuing = False

    if continuing and buf:
        logical_lines.append(buf)

    result: Dict[str, str] = {}
    for entry in logical_lines:
        n = len(entry)
        i = 0
        key_end = n
        while i < n:
            ch = entry[i]
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch in ("=", ":", " ", "\t", "\f"):
                key_end = i
                break
            i += 1

        raw_key = entry[:key_end]
        j = key_end
        while j < n and entry[j] in (" ", "\t", "\f"):
            j += 1
        if j < n and entry[j] in ("=", ":"):
            j += 1
            while j < n and entry[j] in (" ", "\t", "\f"):
                j += 1
        raw_val = entry[j:]

        key = _unescape_prop_text(raw_key)
        val = _unescape_prop_text(raw_val)
        if key:
            result[key] = val

    return result


def dump_properties(pairs: Iterable[Tuple[str, str]], comments: Iterable[str] = ()) -> str:
    """Serialize key-value pairs into standard UTF-8 .properties text."""
    lines: List[str] = []
    for comment in comments:
        for subline in str(comment).splitlines():
            lines.append(f"# {subline}" if subline else "#")
    for key, value in pairs:
        lines.append(f"{_escape_prop_key(key)}={_escape_prop_value(value)}")
    return "\n".join(lines) + "\n"


def _parse_bool(raw: str, default: bool = False) -> bool:
    val = raw.strip().lower()
    if val in ("true", "1", "yes", "on"):
        return True
    if val in ("false", "0", "no", "off"):
        return False
    return default


def _extract_voice_identifiers(source: Any) -> Set[str]:
    """Extract valid voice names/IDs from callable, VoiceLibraryManager, or iterable."""
    if source is None:
        return set()

    if callable(source):
        source = source()
    elif hasattr(source, "list_voices") and callable(source.list_voices):
        source = source.list_voices()

    if source is None:
        return set()
    if isinstance(source, str):
        cleaned = source.strip()
        return {cleaned} if cleaned else set()
    if isinstance(source, bytes):
        return set()

    voices: Set[str] = set()
    if isinstance(source, dict):
        items: Iterable[Any] = source.keys()
    else:
        items = source

    for item in items:
        if isinstance(item, str):
            cleaned = item.strip()
            if cleaned:
                voices.add(cleaned)
        else:
            name = getattr(item, "name", None)
            if isinstance(name, str) and name.strip():
                voices.add(name.strip())
            vid = getattr(item, "id", None)
            if isinstance(vid, str) and vid.strip():
                voices.add(vid.strip())
    return voices


def _normalize_dir_path(raw_path: str | Path) -> Path:
    text = str(raw_path).strip()
    if not text or "\x00" in text:
        raise ValueError("目录路径不能为空或包含非法空字符")
    return Path(text).expanduser().resolve()


class BatchConfigManager:
    """Manages persistent batch TTS scheduler & watch-directory rules via application.properties."""

    def __init__(
        self,
        properties_path: str | Path | None = None,
        valid_voices_provider: Any = None,
    ) -> None:
        if properties_path is not None:
            self.properties_path = Path(properties_path).resolve()
        else:
            self.properties_path = DEFAULT_PROPERTIES_FILE.resolve()

        self.valid_voices_provider = valid_voices_provider
        self._lock = threading.RLock()

        self._enabled: bool = False
        self._interval_sec: float = 10.0
        self._output_dir: str = ""
        self._speech_speed: str = DEFAULT_SPEECH_SPEED
        self._watch_rules: Dict[str, str] = {}

        if self.properties_path.exists():
            self.reload()

    def get_valid_voices(self) -> Set[str]:
        """Return the set of currently valid voice identifiers from the configured provider."""
        return _extract_voice_identifiers(self.valid_voices_provider)

    def reload(self) -> None:
        """Reload scheduler configuration and watch rules from application.properties."""
        with self._lock:
            enabled = False
            interval_sec = 10.0
            output_dir = ""
            speech_speed = DEFAULT_SPEECH_SPEED
            watch_rules: Dict[str, str] = {}

            if self.properties_path.exists():
                raw = self.properties_path.read_text(encoding="utf-8-sig")
                props = parse_properties(raw)

                if KEY_SCHEDULER_ENABLED in props:
                    enabled = _parse_bool(props[KEY_SCHEDULER_ENABLED], default=False)

                if KEY_SCHEDULER_INTERVAL_SEC in props:
                    try:
                        parsed_interval = float(props[KEY_SCHEDULER_INTERVAL_SEC].strip())
                        if not math.isnan(parsed_interval) and not math.isinf(parsed_interval) and parsed_interval > 0:
                            interval_sec = parsed_interval
                    except ValueError:
                        pass

                if KEY_SCHEDULER_OUTPUT_DIR in props:
                    raw_out = props[KEY_SCHEDULER_OUTPUT_DIR].strip()
                    if raw_out:
                        try:
                            output_dir = str(_normalize_dir_path(raw_out))
                        except Exception:
                            output_dir = raw_out

                if KEY_SCHEDULER_SPEECH_SPEED in props:
                    raw_speed = props[KEY_SCHEDULER_SPEECH_SPEED].strip()
                    if raw_speed in SPEECH_SPEED_PRESETS:
                        speech_speed = raw_speed

                grouped: Dict[str, Dict[str, str]] = {}
                for key, val in props.items():
                    match = _WATCH_RULE_KEY_RE.match(key)
                    if not match:
                        continue
                    rule_id, field_name = match.group(1), match.group(2)
                    grouped.setdefault(rule_id, {})[field_name] = val.strip()

                def _sort_rule_id(rid: str) -> Tuple[int, Any]:
                    return (0, int(rid)) if rid.isdigit() else (1, rid)

                for rid in sorted(grouped.keys(), key=_sort_rule_id):
                    entry = grouped[rid]
                    raw_dir = entry.get("dir", "")
                    voice = entry.get("voice", "")
                    if not raw_dir or not voice:
                        continue
                    try:
                        resolved_dir = str(_normalize_dir_path(raw_dir))
                    except Exception:
                        continue
                    existing_key = self._find_rule_key(watch_rules, resolved_dir)
                    if existing_key is not None and existing_key != resolved_dir:
                        del watch_rules[existing_key]
                    watch_rules[resolved_dir] = voice

            self._enabled = enabled
            self._interval_sec = interval_sec
            self._output_dir = output_dir
            self._speech_speed = speech_speed
            self._watch_rules = watch_rules

    @staticmethod
    def _find_rule_key(rules: Dict[str, str], resolved_dir: str) -> str | None:
        if resolved_dir in rules:
            return resolved_dir
        target_norm = os.path.normcase(resolved_dir)
        for existing in rules:
            if os.path.normcase(existing) == target_norm:
                return existing
        return None

    def _persist_locked(
        self,
        enabled: bool,
        interval_sec: float,
        output_dir: str,
        watch_rules: Dict[str, str],
        speech_speed: str = DEFAULT_SPEECH_SPEED,
    ) -> None:
        self.properties_path.parent.mkdir(parents=True, exist_ok=True)
        safe_speed = speech_speed if speech_speed in SPEECH_SPEED_PRESETS else DEFAULT_SPEECH_SPEED
        pairs: List[Tuple[str, str]] = [
            (KEY_SCHEDULER_ENABLED, "true" if enabled else "false"),
            (KEY_SCHEDULER_INTERVAL_SEC, repr(float(interval_sec))),
            (KEY_SCHEDULER_OUTPUT_DIR, output_dir),
            (KEY_SCHEDULER_SPEECH_SPEED, safe_speed),
        ]
        for idx, (watch_dir, voice_name) in enumerate(sorted(watch_rules.items(), key=lambda kv: os.path.normcase(kv[0]))):
            pairs.append((f"batch.watch.{idx}.dir", watch_dir))
            pairs.append((f"batch.watch.{idx}.voice", voice_name))

        payload = dump_properties(
            pairs,
            comments=(
                "IndexTTS Batch TTS Configuration (application.properties)",
                "Managed by BatchConfigManager; UTF-8 encoded key=value properties.",
            ),
        )

        fd, tmp_name = tempfile.mkstemp(
            dir=str(self.properties_path.parent),
            prefix=".app_props_",
            suffix=".tmp",
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
                f.write(payload)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_name, self.properties_path)
        except Exception:
            if os.path.exists(tmp_name):
                try:
                    os.remove(tmp_name)
                except OSError:
                    pass
            raise

    def get_scheduler_config(self) -> Dict[str, Any]:
        """Return a snapshot of scheduler settings."""
        with self._lock:
            speed_key = self._speech_speed if self._speech_speed in SPEECH_SPEED_PRESETS else DEFAULT_SPEECH_SPEED
            preset = SPEECH_SPEED_PRESETS[speed_key]
            return {
                "enabled": self._enabled,
                "interval_sec": self._interval_sec,
                "output_dir": self._output_dir,
                "speech_speed": speed_key,
                "speech_speed_factor": float(preset["factor"]),
                "speech_speed_label": str(preset["label"]),
            }

    def set_speech_speed(self, speech_speed: str) -> Tuple[bool, str]:
        """Validate and persist only the speech speed tier to application.properties."""
        if not isinstance(speech_speed, str) or speech_speed.strip() not in SPEECH_SPEED_PRESETS:
            valid_keys = ", ".join(SPEECH_SPEED_PRESETS.keys())
            return False, f"不支持的语速档位：{speech_speed}（可选：{valid_keys}）"

        target_speed = speech_speed.strip()
        label = str(SPEECH_SPEED_PRESETS[target_speed]["label"])
        with self._lock:
            self._persist_locked(
                self._enabled,
                self._interval_sec,
                self._output_dir,
                self._watch_rules,
                speech_speed=target_speed,
            )
            self._speech_speed = target_speed
        return True, f"语速已切换为：{label}，下一个转换文件即生效"

    def set_scheduler(
        self,
        enabled: bool,
        interval_sec: float | int,
        output_dir: str | Path,
        speech_speed: str | None = None,
    ) -> Tuple[bool, str]:
        """Validate and persist scheduler settings to application.properties."""
        if not isinstance(enabled, bool):
            return False, "enabled 参数必须为布尔值"

        if isinstance(interval_sec, bool):
            return False, "扫描间隔必须为大于 0 的数值"
        try:
            interval_val = float(interval_sec)
        except (TypeError, ValueError):
            return False, "扫描间隔必须为大于 0 的数值"

        if math.isnan(interval_val) or math.isinf(interval_val) or interval_val <= 0:
            return False, f"扫描间隔必须大于 0（当前值：{interval_sec}）"

        if output_dir is None or not str(output_dir).strip():
            return False, "输出目录不能为空"

        validated_speed: str | None = None
        if speech_speed is not None:
            if not isinstance(speech_speed, str) or speech_speed.strip() not in SPEECH_SPEED_PRESETS:
                valid_keys = ", ".join(SPEECH_SPEED_PRESETS.keys())
                return False, f"不支持的语速档位：{speech_speed}（可选：{valid_keys}）"
            validated_speed = speech_speed.strip()

        try:
            resolved_out = _normalize_dir_path(output_dir)
            if resolved_out.exists() and not resolved_out.is_dir():
                return False, f"输出目录路径已存在且不是目录：{resolved_out}"
            resolved_out.mkdir(parents=True, exist_ok=True)
            probe = resolved_out / ".batch_write_probe.tmp"
            try:
                probe.write_text("ok", encoding="utf-8")
            finally:
                if probe.exists():
                    probe.unlink()
        except Exception as exc:
            return False, f"输出目录不合法或不可写：{exc}"

        out_str = str(resolved_out)
        with self._lock:
            target_speed = validated_speed if validated_speed is not None else self._speech_speed
            self._persist_locked(
                enabled,
                interval_val,
                out_str,
                self._watch_rules,
                speech_speed=target_speed,
            )
            self._enabled = enabled
            self._interval_sec = interval_val
            self._output_dir = out_str
            self._speech_speed = target_speed
        return True, f"定时调度配置已保存至 {self.properties_path}"

    def get_watch_rules(self) -> Dict[str, str]:
        """Return a copy of configured {resolved_dir_str: voice_name} rules."""
        with self._lock:
            return dict(self._watch_rules)

    def set_watch_rule(self, watch_dir: str | Path, voice_name: str) -> Tuple[bool, str]:
        """Validate directory & voice existence, then persist watch mapping."""
        if watch_dir is None or not str(watch_dir).strip():
            return False, "监听目录不能为空"

        if not isinstance(voice_name, str) or not voice_name.strip():
            return False, "音色名称不能为空"
        voice = voice_name.strip()

        valid_voices = self.get_valid_voices()
        if voice not in valid_voices:
            return False, f"音色「{voice}」在音色库中不存在"

        try:
            resolved_dir = _normalize_dir_path(watch_dir)
        except Exception as exc:
            return False, f"监听目录路径不合法：{exc}"

        if not resolved_dir.exists() or not resolved_dir.is_dir():
            return False, f"监听目录不存在或不是有效目录：{resolved_dir}"

        resolved_str = str(resolved_dir)
        with self._lock:
            updated_rules = dict(self._watch_rules)
            existing_key = self._find_rule_key(updated_rules, resolved_str)
            if existing_key is not None and existing_key != resolved_str:
                del updated_rules[existing_key]
            updated_rules[resolved_str] = voice

            self._persist_locked(
                self._enabled,
                self._interval_sec,
                self._output_dir,
                updated_rules,
                speech_speed=self._speech_speed,
            )
            self._watch_rules = updated_rules
        return True, f"已保存目录监听规则：{resolved_str} -> {voice}"

    def remove_watch_rule(self, watch_dir: str | Path) -> Tuple[bool, str]:
        """Remove a configured directory watch rule and persist changes."""
        if watch_dir is None or not str(watch_dir).strip():
            return False, "监听目录不能为空"

        try:
            resolved_str = str(_normalize_dir_path(watch_dir))
        except Exception as exc:
            return False, f"监听目录路径不合法：{exc}"

        with self._lock:
            existing_key = self._find_rule_key(self._watch_rules, resolved_str)
            if existing_key is None:
                return False, f"未找到该目录的监听规则：{resolved_str}"

            updated_rules = dict(self._watch_rules)
            del updated_rules[existing_key]
            self._persist_locked(
                self._enabled,
                self._interval_sec,
                self._output_dir,
                updated_rules,
                speech_speed=self._speech_speed,
            )
            self._watch_rules = updated_rules
        return True, f"已移除目录监听规则：{existing_key}"
