# AGENTS.md — IndexTTS 独立初始化与零上下文交接

## 1. 核心入口与目录职责
- `01_runtime/`：便携式运行环境与核心业务代码（内含 `python.exe` 3.10.16、`ffmpeg/bin/ffmpeg.exe`、`checkpoints/` 权重）。
  - `01_runtime/webui.py`：主 TTS Gradio WebUI（默认 `127.0.0.1:9872`，支持 `INDEXTTS_PORT` / `INDEXTTS_HOST` / `INDEXTTS_APP_CONFIG` 隔离）。
  - `01_runtime/app.py`：多工具总控入口（默认 `127.0.0.1:9874`）；`01_runtime/run.ps1`（`-Mode main|tts`）与 `start.bat` 为官方启动包装。
  - `01_runtime/indextts/`：TTS 推理核心（`infer.py`、`cli.py`、`gpt/`、`BigVGAN/`、`vqvae/`）及业务服务 `app_services/`（`config_manager.py`、`voice_library.py`、`synthesis_service.py`）。
  - `01_runtime/tests/`：既有测试（含离线单元/场景测试与真实 GPU E2E 测试）。
- `02_data_and_artifacts/`：运行期数据、音色库、输入/中间/输出音频与 `data/app_config.json`（已被 `.gitignore` 忽略）。
- `03_external_extras/`：外部辅助脚本、样例与独立 `.venv`（非主链路启动依赖，已忽略）。
- `scripts/`：独立基础设施脚本（只读自检、隔离探活、离线快测）。

## 2. 运行前提与缺失项
- **运行前提**：Windows + PowerShell 5.1（UTF-8）；使用 `01_runtime\python.exe`（严禁混用系统 Python）；依赖 `01_runtime\ffmpeg\bin\ffmpeg.exe` 与 `01_runtime\checkpoints\` 下 6 项权重/配置（`config.yaml`、`bpe.model`、`unigram_12000.vocab`、`dvae.pth`、`gpt.pth`、`bigvgan_generator.pth`）；本地独立运行，无需数据库、Redis 或外部 API Key。
- **当前环境实测缺失项**：**0 项**（`scripts/check_env.ps1` 返回 `STATUS=OK`，exit=0；Python 3.10.16、FFmpeg、10/10 核心依赖包、6/6 模型文件、RTX 4060 8GB GPU、`app_config.json` 及 9872/9874 端口均就绪）。

## 3. 启停与验证命令（Windows PowerShell 5.1）
- **只读环境自检**（纯只读、~1.7s，不触发 torch/gradio 冷导入）：
  ```powershell
  powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\check_env.ps1
  ```
- **主链路隔离探活**（CLI `--help` + 隔离端口 `19872` & 临时配置启动 `webui.py` + HTTP `/` & `/config` 探活 + 退出回收进程树与临时目录，~7.3s）：
  ```powershell
  powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\verify_main.ps1
  ```
- **人工启动业务服务**（前台常驻，仅限用户交互，**禁止 Agent 在无超时下前台阻塞运行**）：
  ```powershell
  powershell -NoProfile -ExecutionPolicy Bypass -File .\01_runtime\run.ps1 -Mode tts   # 127.0.0.1:9872
  powershell -NoProfile -ExecutionPolicy Bypass -File .\01_runtime\run.ps1 -Mode main  # 127.0.0.1:9874
  ```
- **CLI 最小推理入口**（在 `01_runtime` 目录运行）：
  ```powershell
  .\python.exe -B .\indextts\cli.py "测试文本" -v .\tests\sample_prompt.wav -o ..\02_data_and_artifacts\outputs\cli_test.wav
  ```

## 4. 离线快测命令与基线
- **秒级离线快测入口**（零 GPU、零权重加载、零网络，失败必返非 0）：
  ```powershell
  powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\test_offline.ps1
  ```
- **当前基线**：**11 个用例全部通过（11/11 PASS，耗时 ~1.8s~2.3s，exit=0）**：
  - `tests.test_config_manager`（1）
  - `tests.test_voice_library`（1）
  - `tests.test_voice_upload_scenarios`（4 个测试方法，覆盖正常/异常/并发上传场景）
  - `tests.test_issue1_completeness...test_retry_and_clause_split_fallback_recovers_truncated_sentence`（1）
  - `scripts/test_offline_smoke.py`（4：文本清洗与时长估算、分句/子句兜底、`txt/srt` 读取、CLI 缺音色离线校验）
- **重型 GPU E2E 测试**（按需显式运行，不含在离线快测中）：
  ```powershell
  Push-Location 01_runtime; .\python.exe -B -m unittest tests.test_issue2_speed -v; Pop-Location
  ```

## 5. 已知阻塞与立即可执行的下一步任务
- **已知阻塞**：**无硬阻塞**（自检、主链路隔离探活、离线快测均 PASS）。
- **当前环境立即可执行的下一步任务**：
  1. **补齐 M1~M5 代码审查中优改进**：FFmpeg 转码加 `-t 30` 时长上限与 `OSError` 捕获、静音检测窗口对齐前 10s、损坏 WAV 区分 `DECODE_FAILED`、`webui.py` 路径输出加 `html.escape()` 并收紧 `allowed_paths`，改完后跑 `scripts/test_offline.ps1` 与 `scripts/verify_main.ps1` 回归。
  2. **运行 GPU 端到端速度与完整性回归**：在 `01_runtime` 下运行 `tests.test_issue1_completeness` 与 `tests.test_issue2_speed` 复验 RTX 4060 极速模式 RTF 与零丢字。
  3. **为 `app.py`（总控入口）补充隔离探活参数**：当前 `verify_main.ps1` 已覆盖主 TTS 服务 `webui.py` 与 `cli.py`，后续可按需扩展对 `app.py`（9874）的隔离端口支持与探活检查。
