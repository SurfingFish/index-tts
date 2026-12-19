import json
import os
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Tuple


PROJECT_ROOT = Path(__file__).resolve().parents[2]
WORKSPACE_ROOT = PROJECT_ROOT.parent if PROJECT_ROOT.name == "01_runtime" else PROJECT_ROOT


def _default_data_base() -> Path:
    artifacts_root = WORKSPACE_ROOT / "02_data_and_artifacts"
    if (artifacts_root / "data").exists():
        return artifacts_root
    return WORKSPACE_ROOT


DEFAULT_CONFIG_FILE = _default_data_base() / "data" / "app_config.json"


@dataclass
class PathConfig:
    input_dir: str = "data/inputs"
    output_dir: str = "data/outputs"
    intermediate_dir: str = "data/intermediate"
    voice_library_dir: str = "data/voices"


class ConfigManager:
    """Manages persistent, web-configurable directory paths for IndexTTS."""

    def __init__(self, config_path: str | Path | None = None, base_dir: str | Path | None = None):
        self.base_dir = Path(base_dir).resolve() if base_dir else _default_data_base()
        env_cfg = os.environ.get("INDEXTTS_APP_CONFIG")
        if config_path is not None:
            self.config_path = Path(config_path).resolve()
        elif env_cfg:
            self.config_path = Path(env_cfg).resolve()
        else:
            self.config_path = (self.base_dir / "data" / "app_config.json").resolve()

        self.config: PathConfig = self._load_or_init()
        self.ensure_directories()

    def _load_or_init(self) -> PathConfig:
        if self.config_path.exists():
            try:
                raw = json.loads(self.config_path.read_text(encoding="utf-8"))
                defaults = asdict(PathConfig())
                merged = {k: str(raw.get(k, defaults[k])).strip() or defaults[k] for k in defaults}
                return PathConfig(**merged)
            except Exception:
                pass
        cfg = PathConfig()
        self._write_config(cfg)
        return cfg

    def _write_config(self, cfg: PathConfig) -> None:
        self.config_path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(asdict(cfg), ensure_ascii=False, indent=2)
        fd, tmp_name = tempfile.mkstemp(dir=str(self.config_path.parent), suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(payload)
            os.replace(tmp_name, self.config_path)
        except Exception:
            if os.path.exists(tmp_name):
                os.remove(tmp_name)
            raise

    def resolve_path(self, raw_path: str) -> Path:
        p = Path(raw_path.strip()).expanduser()
        if not p.is_absolute():
            p = self.base_dir / p
        return p.resolve()

    def get_raw_paths(self) -> Dict[str, str]:
        return asdict(self.config)

    def get_resolved_paths(self) -> Dict[str, Path]:
        return {
            "input_dir": self.resolve_path(self.config.input_dir),
            "output_dir": self.resolve_path(self.config.output_dir),
            "intermediate_dir": self.resolve_path(self.config.intermediate_dir),
            "voice_library_dir": self.resolve_path(self.config.voice_library_dir),
        }

    def ensure_directories(self) -> Dict[str, Path]:
        resolved = self.get_resolved_paths()
        for path in resolved.values():
            path.mkdir(parents=True, exist_ok=True)
        return resolved

    def _validate_and_prepare_dir(self, label: str, raw_path: str) -> Path:
        if not raw_path or not raw_path.strip():
            raise ValueError(f"{label} 不能为空")
        resolved = self.resolve_path(raw_path)
        resolved.mkdir(parents=True, exist_ok=True)
        probe = resolved / ".write_test.tmp"
        try:
            probe.write_text("ok", encoding="utf-8")
            probe.unlink()
        except Exception as exc:
            raise PermissionError(f"{label} 不可写 ({resolved}): {exc}") from exc
        return resolved

    def update_paths(
        self,
        input_dir: str,
        output_dir: str,
        intermediate_dir: str,
        voice_library_dir: str,
    ) -> Tuple[bool, str, Dict[str, str]]:
        try:
            self._validate_and_prepare_dir("输入文件保存路径", input_dir)
            self._validate_and_prepare_dir("最终输出音频路径", output_dir)
            self._validate_and_prepare_dir("中间过程音频路径", intermediate_dir)
            self._validate_and_prepare_dir("音色库保存路径", voice_library_dir)
        except Exception as exc:
            return False, f"配置校验失败：{exc}", self.get_raw_paths()

        new_cfg = PathConfig(
            input_dir=input_dir.strip(),
            output_dir=output_dir.strip(),
            intermediate_dir=intermediate_dir.strip(),
            voice_library_dir=voice_library_dir.strip(),
        )
        self._write_config(new_cfg)
        self.config = new_cfg
        return True, f"路径配置已保存至 {self.config_path}", self.get_raw_paths()

    def reset_defaults(self) -> Tuple[bool, str, Dict[str, str]]:
        cfg = PathConfig()
        self._write_config(cfg)
        self.config = cfg
        self.ensure_directories()
        return True, "已恢复默认路径配置并保存", self.get_raw_paths()
