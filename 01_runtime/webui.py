import html
import os
import sys
import threading
import warnings
from pathlib import Path
from typing import Optional

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)
indextts_dir = os.path.join(current_dir, "indextts")
if indextts_dir not in sys.path:
    sys.path.insert(0, indextts_dir)

import gradio as gr

from config import configure_local_network_env, webui_host, webui_port_infer_tts
from indextts.app_services.batch_properties import (
    DEFAULT_SPEECH_SPEED,
    SPEECH_SPEED_PRESETS,
)
from indextts.app_services.batch_service import BatchAutomationService
from indextts.app_services.config_manager import ConfigManager
from indextts.app_services.synthesis_service import (
    SynthesisService,
    parse_sentences,
    read_text_file,
)
from indextts.app_services.voice_library import (
    MAX_UPLOAD_SIZE_MB,
    MIN_AUDIO_DURATION_SEC,
    SUPPORTED_AUDIO_LABEL,
    SUPPORTED_VIDEO_LABEL,
    VoiceLibraryManager,
    VoiceUploadResult,
)

configure_local_network_env()


CUSTOM_CSS = """
.app-header {
    background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
    color: #f8fafc;
    padding: 20px 26px;
    border-radius: 14px;
    margin-bottom: 14px;
}
.app-header h1 {
    margin: 0 0 6px 0;
    font-size: 24px;
    font-weight: 700;
    color: #ffffff;
}
.app-header p {
    margin: 0;
    color: #cbd5e1;
    font-size: 14px;
}
.step-card {
    border: 1px solid #e2e8f0;
    border-radius: 12px;
    padding: 14px;
    background: #ffffff;
}
.status-box {
    padding: 10px 14px;
    border-radius: 10px;
    background: #f8fafc;
    border: 1px solid #cbd5e1;
    font-size: 13px;
    line-height: 1.6;
}
.scope-box {
    padding: 12px 14px;
    border-radius: 10px;
    background: #eff6ff;
    border: 1px solid #bfdbfe;
    color: #1e3a8a;
    font-size: 13px;
    line-height: 1.65;
    margin-bottom: 8px;
}
.diag-ok {
    padding: 12px 14px;
    border-radius: 10px;
    background: #ecfdf5;
    border: 1px solid #6ee7b7;
    color: #065f46;
    font-size: 13px;
    line-height: 1.65;
}
.diag-err {
    padding: 12px 14px;
    border-radius: 10px;
    background: #fef2f2;
    border: 1px solid #fca5a5;
    color: #991b1b;
    font-size: 13px;
    line-height: 1.65;
}
.diag-err ul, .diag-ok ul {
    margin: 6px 0 0 18px;
    padding: 0;
}
.kpi-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 12px;
    margin-bottom: 12px;
}
@media (max-width: 960px) {
    .kpi-grid {
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }
}
@media (max-width: 560px) {
    .kpi-grid {
        grid-template-columns: 1fr;
    }
}
.kpi-card {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 10px;
    padding: 14px 16px;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    min-width: 0;
}
.kpi-label {
    font-size: 12px;
    font-weight: 600;
    color: #64748b;
    letter-spacing: 0.02em;
    margin-bottom: 6px;
}
.kpi-value {
    font-size: 17px;
    font-weight: 700;
    color: #0f172a;
    line-height: 1.4;
    word-break: break-word;
}
.kpi-sub {
    font-size: 12px;
    color: #475569;
    margin-top: 8px;
    line-height: 1.55;
    word-break: break-all;
}
.kpi-sub code {
    font-size: 11px;
    background: #f1f5f9;
    color: #1e293b;
    padding: 1px 5px;
    border-radius: 4px;
}
.badge-ok {
    display: inline-block;
    padding: 2px 9px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 600;
    background: #ecfdf5;
    color: #065f46;
    border: 1px solid #a7f3d0;
    vertical-align: middle;
}
.badge-warn {
    display: inline-block;
    padding: 2px 9px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 600;
    background: #fffbeb;
    color: #92400e;
    border: 1px solid #fde68a;
    vertical-align: middle;
}
.badge-idle {
    display: inline-block;
    padding: 2px 9px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 600;
    background: #f1f5f9;
    color: #475569;
    border: 1px solid #cbd5e1;
    vertical-align: middle;
}
.guard-bar {
    padding: 9px 14px;
    border-radius: 8px;
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-left: 3px solid #334155;
    color: #334155;
    font-size: 12.5px;
    line-height: 1.55;
    margin: 8px 0 12px 0;
}
"""

BATCH_GUARD_BAR_HTML = (
    "<div class='guard-bar'>"
    "<b>🛡️ 自动化护栏：</b>"
    "仅扫描已配置目录 · 自动过滤 0 字节与 &gt;10万字文本 · 转换中文件锁定防改删移 · 成功后移入 <code>done/</code>"
    "</div>"
)

BATCH_SPEECH_SPEED_CHOICES = [
    (str(meta["label"]), key)
    for key, meta in SPEECH_SPEED_PRESETS.items()
]


UPLOAD_SCOPE_HTML = (
    "<div class='scope-box'>"
    "<b>📋 参考音色上传适用范围与规范</b><br>"
    f"• <b>支持音频格式</b>：{SUPPORTED_AUDIO_LABEL}<br>"
    f"• <b>支持视频格式（自动提取人声音轨）</b>：{SUPPORTED_VIDEO_LABEL}<br>"
    f"• <b>时长与质量要求</b>：建议 <b>3 ~ 10 秒</b> 清晰单人声（最短 ≥ {MIN_AUDIO_DURATION_SEC:.0f} 秒，禁止纯静音；超过 10 秒推理时自动截取前 10 秒）<br>"
    f"• <b>单文件体积上限</b>：≤ {MAX_UPLOAD_SIZE_MB} MB"
    "</div>"
)


def _render_upload_diagnostic(res: VoiceUploadResult) -> str:
    esc_title = html.escape(res.title)
    esc_reason = html.escape(res.reason)
    esc_code = html.escape(res.error_code)
    tips_html = ""
    if res.suggestions:
        items = "".join(f"<li>{html.escape(s)}</li>" for s in res.suggestions)
        heading = "优化建议" if res.ok else "改进方案 / 解决步骤"
        tips_html = f"<div style='margin-top:6px;'><b>💡 {heading}：</b><ul>{items}</ul></div>"

    if res.ok:
        return (
            f"<div class='diag-ok'>"
            f"<b>✅ {esc_title}</b><br>"
            f"{esc_reason}"
            f"{tips_html}"
            f"</div>"
        )
    return (
        f"<div class='diag-err'>"
        f"<b>❌ 上传/解析失败：{esc_title}</b> <code style='opacity:0.8'>[{esc_code}]</code><br>"
        f"<b>失败原因：</b>{esc_reason}"
        f"{tips_html}"
        f"</div>"
    )


def _render_action_feedback(ok: bool, message: str) -> str:
    esc_msg = html.escape(str(message or ""))
    if ok:
        return f"<div class='diag-ok'><b>✅ {esc_msg}</b></div>"
    return f"<div class='diag-err'><b>❌ {esc_msg}</b></div>"


def _format_size_and_chars(size_bytes: int, char_count: int) -> str:
    try:
        sz = max(0, int(size_bytes or 0))
    except (TypeError, ValueError):
        sz = 0
    try:
        chars = max(0, int(char_count or 0))
    except (TypeError, ValueError):
        chars = 0

    if sz < 1024:
        size_str = f"{sz} B"
    elif sz < 1024 * 1024:
        size_str = f"{sz / 1024:.1f} KB"
    else:
        size_str = f"{sz / (1024 * 1024):.2f} MB"
    return f"{size_str} / {chars:,} 字"


def _format_batch_records_rows(snapshot: dict) -> list:
    status_labels = {
        "completed": "✅ 已完成",
        "filtered": "🚫 已过滤",
        "failed": "❌ 失败",
    }
    rows = []
    recent = snapshot.get("recent_records", []) or []
    if recent:
        for rec in recent:
            ts = str(rec.get("timestamp", "") or "").replace("T", " ")
            raw_path = str(rec.get("file_path", "") or "")
            filename = str(rec.get("filename") or (Path(raw_path).name if raw_path else ""))
            raw_status = str(rec.get("status", "") or "")
            status_text = status_labels.get(raw_status, raw_status)
            size_chars = _format_size_and_chars(rec.get("size_bytes", 0), rec.get("char_count", 0))
            voice_name = str(rec.get("voice_name", "") or "")
            detail = str(rec.get("detail", "") or "")
            rows.append([ts, filename, status_text, size_chars, voice_name, detail])
        return rows

    for rec in snapshot.get("failed_records", []) or []:
        ts = str(rec.get("failed_at", "") or "").replace("T", " ")
        raw_path = str(rec.get("path", "") or "")
        filename = Path(raw_path).name if raw_path else ""
        size_chars = _format_size_and_chars(rec.get("size", 0), 0)
        voice_name = str(rec.get("voice", "") or "")
        err_type = str(rec.get("error_type", "") or "")
        err_msg = str(rec.get("error", "") or "")
        detail = f"[{err_type}] {err_msg}" if err_type else err_msg
        rows.append([ts, filename, "❌ 失败", size_chars, voice_name, detail])
    return rows


def _render_batch_dashboard_html(snapshot: dict) -> str:
    props_path = html.escape(str(snapshot.get("properties_path", "") or ""))
    sched_cfg = snapshot.get("scheduler_config", {}) or {}
    status = snapshot.get("status", {}) or {}
    stats = snapshot.get("stats", {}) or {}
    rules_count = len(snapshot.get("watch_rules_rows", []) or [])

    running = bool(status.get("running", False))
    busy = bool(status.get("busy", False))
    mode_raw = str(status.get("mode", "event_driven") or "event_driven")
    mode_label = (
        "事件驱动 (ReadDirectoryChangesW)"
        if mode_raw == "event_driven"
        else "定时轮询模式"
    )
    watch_events = html.escape(str(status.get("watch_events_received", 0)))
    watched_dirs_count = html.escape(str(status.get("watched_dirs_count", 0)))
    total_runs = html.escape(str(status.get("total_runs", 0)))
    skipped_overlaps = html.escape(str(status.get("skipped_overlaps", 0)))
    last_run_at = html.escape(str(status.get("last_run_at") or "暂无").replace("T", " "))
    last_error_raw = status.get("last_error")
    last_error_html = (
        f"<br>最近异常：<code>{html.escape(str(last_error_raw))}</code>"
        if last_error_raw
        else ""
    )

    enabled = bool(sched_cfg.get("enabled", False))
    enabled_text = "已启用" if enabled else "未启用"
    output_dir = html.escape(str(sched_cfg.get("output_dir", "") or "（未配置）"))
    speed_key = str(sched_cfg.get("speech_speed", DEFAULT_SPEECH_SPEED) or DEFAULT_SPEECH_SPEED)
    default_speed_label = str(SPEECH_SPEED_PRESETS[DEFAULT_SPEECH_SPEED]["label"])
    speed_label = html.escape(
        str(
            sched_cfg.get("speech_speed_label")
            or SPEECH_SPEED_PRESETS.get(speed_key, {}).get("label")
            or default_speed_label
        )
    )

    completed_cnt = html.escape(str(stats.get("completed", 0)))
    filtered_cnt = html.escape(str(stats.get("filtered", 0)))
    failed_cnt = html.escape(str(stats.get("failed", 0)))

    if running:
        engine_badge = "<span class='badge-ok'>● 运行中</span>"
    else:
        engine_badge = "<span class='badge-idle'>○ 已停止</span>"
    if busy:
        engine_badge += " <span class='badge-warn'>处理中</span>"

    card_1 = (
        "<div class='kpi-card'>"
        "<div class='kpi-label'>监听引擎状态</div>"
        f"<div class='kpi-value'>{engine_badge}</div>"
        "<div class='kpi-sub'>"
        f"模式：<b>{html.escape(mode_label)}</b><br>"
        f"捕获事件：<b>{watch_events}</b> 次 · 触发扫描：<b>{total_runs}</b> 轮"
        f"{last_error_html}"
        "</div>"
        "</div>"
    )

    current_file_raw = snapshot.get("current_file") or stats.get("current_file")
    if current_file_raw:
        current_name = html.escape(Path(str(current_file_raw)).name)
        current_full = html.escape(str(current_file_raw))
        card_2_value = f"<span title='{current_full}'>{current_name}</span>"
        card_2_sub = (
            "<span class='badge-warn'>🔒 OS 内核独占锁保护中，禁止改/删/移</span><br>"
            f"路径：<code>{current_full}</code>"
        )
    else:
        card_2_value = "<span class='badge-idle'>空闲等待目录变动</span>"
        card_2_sub = (
            f"最近扫描：<code>{last_run_at}</code><br>"
            "串行独占执行，无并发显存冲突"
        )

    card_2 = (
        "<div class='kpi-card'>"
        "<div class='kpi-label'>当前正在处理</div>"
        f"<div class='kpi-value'>{card_2_value}</div>"
        f"<div class='kpi-sub'>{card_2_sub}</div>"
        "</div>"
    )

    card_3 = (
        "<div class='kpi-card'>"
        "<div class='kpi-label'>处理统计（已完成 / 已过滤 / 失败）</div>"
        "<div class='kpi-value'>"
        f"<span style='color:#065f46'>{completed_cnt}</span> / "
        f"<span style='color:#92400e'>{filtered_cnt}</span> / "
        f"<span style='color:#991b1b'>{failed_cnt}</span>"
        "</div>"
        "<div class='kpi-sub'>"
        f"已完成 <b>{completed_cnt}</b> · 已过滤 <b>{filtered_cnt}</b> · 失败 <b>{failed_cnt}</b><br>"
        f"跳过重入：<b>{skipped_overlaps}</b> 次"
        "</div>"
        "</div>"
    )

    active_watch_note = (
        f"内核活跃监听 {watched_dirs_count} 个"
        if running and mode_raw == "event_driven"
        else f"自动开关：{enabled_text}"
    )
    card_4 = (
        "<div class='kpi-card'>"
        "<div class='kpi-label'>监控目录与语速配置</div>"
        f"<div class='kpi-value'>{html.escape(str(rules_count))} 个监控目录</div>"
        "<div class='kpi-sub'>"
        f"当前语速：<span class='badge-ok'>{speed_label}</span><br>"
        f"{html.escape(active_watch_note)}<br>"
        f"配置：<code>{props_path}</code><br>"
        f"输出：<code>{output_dir}</code>"
        "</div>"
        "</div>"
    )

    return f"<div class='kpi-grid'>{card_1}{card_2}{card_3}{card_4}</div>"


def _render_batch_status_html(snapshot: dict) -> str:
    return _render_batch_dashboard_html(snapshot)


def build_demo(
    config_manager: Optional[ConfigManager] = None,
    voice_library: Optional[VoiceLibraryManager] = None,
    synthesis_service: Optional[SynthesisService] = None,
    batch_service: Optional[BatchAutomationService] = None,
) -> gr.Blocks:
    cm = config_manager or ConfigManager()
    vm = voice_library or VoiceLibraryManager(cm)
    svc = synthesis_service or SynthesisService(cm, vm)
    infer_lock = batch_service.infer_lock if batch_service is not None else threading.Lock()
    batch_svc = batch_service or BatchAutomationService(cm, vm, svc, infer_lock=infer_lock)

    init_batch_snapshot = batch_svc.get_snapshot()
    init_sched_cfg = init_batch_snapshot["scheduler_config"]
    if (
        init_sched_cfg.get("enabled")
        and init_batch_snapshot["watch_rules_rows"]
        and str(init_sched_cfg.get("output_dir", "") or "").strip()
        and not init_batch_snapshot["status"].get("running", False)
    ):
        batch_svc.start_scheduler()
        init_batch_snapshot = batch_svc.get_snapshot()
        init_sched_cfg = init_batch_snapshot["scheduler_config"]

    def _voice_dropdown_update(selected_id: Optional[str] = None):
        choices = vm.get_dropdown_choices()
        valid_ids = [cid for _, cid in choices]
        if selected_id and selected_id in valid_ids:
            value = selected_id
        elif valid_ids:
            value = valid_ids[0]
        else:
            value = None
        return gr.update(choices=choices, value=value)

    def _batch_voice_dropdown_update(preferred_name: Optional[str] = None):
        voice_names = [v.name for v in vm.list_voices()]
        if preferred_name and preferred_name in voice_names:
            value = preferred_name
        elif voice_names:
            value = voice_names[0]
        else:
            value = None
        return gr.update(choices=voice_names, value=value)

    def _voice_preview_path(voice_id: Optional[str]) -> Optional[str]:
        if not voice_id:
            return None
        p = vm.get_voice_audio_path(voice_id)
        return str(p) if p else None

    def _format_paths_summary() -> str:
        resolved = cm.get_resolved_paths()
        return (
            f"<div class='status-box'>"
            f"<b>当前生效目录（配置文件：<code>{html.escape(str(cm.config_path))}</code>）</b><br>"
            f"• 输入文件保存目录：<code>{html.escape(str(resolved['input_dir']))}</code><br>"
            f"• 中间过程音频目录：<code>{html.escape(str(resolved['intermediate_dir']))}</code><br>"
            f"• 最终输出音频目录：<code>{html.escape(str(resolved['output_dir']))}</code><br>"
            f"• 音色参考库目录：<code>{html.escape(str(resolved['voice_library_dir']))}</code>"
            f"</div>"
        )

    def on_select_voice(voice_id):
        return _voice_preview_path(voice_id)

    def on_refresh_voices(current_id, current_batch_voice=None):
        choices = vm.get_dropdown_choices()
        valid_ids = [cid for _, cid in choices]
        selected = current_id if current_id in valid_ids else (valid_ids[0] if valid_ids else None)
        preview = _voice_preview_path(selected)
        return (
            gr.update(choices=choices, value=selected),
            preview,
            vm.get_table_rows(),
            gr.update(choices=choices, value=selected),
            preview,
            _batch_voice_dropdown_update(current_batch_voice),
        )

    def on_upload_text_file(file_path):
        if not file_path:
            return gr.update(), "未选择文本文件。"
        try:
            content = read_text_file(file_path)
            sents = parse_sentences(content)
            return content, f"已成功解析文件 `{Path(file_path).name}`，共识别 **{len(sents)}** 句待合成文本。"
        except Exception as exc:
            return gr.update(), f"文本文件解析失败：{exc}"

    def on_preview_parse(text):
        sents = parse_sentences(text or "")
        if not sents:
            return "当前没有可解析的文本，请输入文字或上传文本文件。"
        preview_lines = [f"{i}. {s}" for i, s in enumerate(sents[:30], start=1)]
        if len(sents) > 30:
            preview_lines.append(f"...（其余 {len(sents) - 30} 句已省略预览）")
        return f"共解析出 **{len(sents)}** 句：\n\n" + "\n".join(preview_lines)

    def on_precheck_media(media_file):
        if not media_file:
            return ""
        res = vm.precheck_upload(media_file)
        if not res.ok:
            gr.Warning(f"{res.title}：{res.reason}")
        return _render_upload_diagnostic(res)

    def on_add_voice(media_file, voice_name, voice_desc):
        res = vm.add_voice_detailed(media_file, name=voice_name or "", description=voice_desc or "")
        status_html = _render_upload_diagnostic(res)
        if not res.ok:
            gr.Warning(f"{res.title}：{res.reason}")
            return (
                status_html,
                gr.update(),
                gr.update(),
                gr.update(),
                gr.update(),
                vm.get_table_rows(),
                gr.update(),
                gr.update(),
                gr.update(),
                gr.update(),
            )

        gr.Info(res.title)
        selected_id = res.profile.id if res.profile else None
        selected_name = res.profile.name if res.profile else None
        dd_main = _voice_dropdown_update(selected_id)
        dd_manage = _voice_dropdown_update(selected_id)
        dd_batch = _batch_voice_dropdown_update(selected_name)
        preview = _voice_preview_path(selected_id)
        rows = vm.get_table_rows()
        return status_html, dd_main, preview, dd_manage, preview, rows, "", "", None, dd_batch

    def on_delete_voice(voice_id):
        ok, msg = vm.delete_voice(voice_id)
        choices = vm.get_dropdown_choices()
        new_id = choices[0][1] if choices else None
        preview = _voice_preview_path(new_id)
        rows = vm.get_table_rows()
        status_html = (
            f"<div class='diag-ok'><b>✅ {html.escape(msg)}</b></div>"
            if ok
            else f"<div class='diag-err'><b>❌ {html.escape(msg)}</b></div>"
        )
        return (
            status_html,
            gr.update(choices=choices, value=new_id),
            preview,
            gr.update(choices=choices, value=new_id),
            preview,
            rows,
            _batch_voice_dropdown_update(),
        )

    def on_generate(voice_id, text_input, uploaded_file, task_label, speed_mode, progress=gr.Progress()):
        def _cb(frac, desc):
            progress(frac, desc=desc)

        use_fast = str(speed_mode or "").startswith("⚡")
        try:
            with infer_lock:
                res = svc.synthesize(
                    voice_id=voice_id,
                    text=text_input,
                    uploaded_text_file=uploaded_file,
                    task_label=task_label or "",
                    fast_mode=use_fast,
                    progress_cb=_cb,
                )
            summary = (
                f"### ✅ 语音生成完成（耗时 {res.elapsed_sec}s）\n"
                f"- **任务编号**：`{res.task_id}`\n"
                f"- **使用音色**：{res.voice_name}\n"
                f"- **解析分句**：共 {len(res.sentences)} 句\n"
                f"- **输入文本已保存**：`{res.saved_input_path}`\n"
                f"- **中间过程音频目录**：`{res.intermediate_dir}`（{len(res.intermediate_files)} 个分段 WAV）\n"
                f"- **最终输出音频路径**：`{res.final_audio_path}`"
            )
            return str(res.final_audio_path), summary, svc.list_recent_outputs()
        except Exception as exc:
            return None, f"### ❌ 生成失败\n原因：{exc}", svc.list_recent_outputs()

    def on_save_paths(in_dir, out_dir, mid_dir, v_dir):
        ok, msg, raw = cm.update_paths(in_dir, out_dir, mid_dir, v_dir)
        choices = vm.get_dropdown_choices()
        new_id = choices[0][1] if choices else None
        preview = _voice_preview_path(new_id)
        status_md = f"✅ {msg}" if ok else f"❌ {msg}"
        return (
            status_md,
            _format_paths_summary(),
            raw["input_dir"],
            raw["output_dir"],
            raw["intermediate_dir"],
            raw["voice_library_dir"],
            gr.update(choices=choices, value=new_id),
            preview,
            gr.update(choices=choices, value=new_id),
            preview,
            vm.get_table_rows(),
            svc.list_recent_outputs(),
            _batch_voice_dropdown_update(),
        )

    def on_reset_paths():
        ok, msg, raw = cm.reset_defaults()
        return on_save_paths(
            raw["input_dir"],
            raw["output_dir"],
            raw["intermediate_dir"],
            raw["voice_library_dir"],
        )

    def on_save_batch_config(enabled, interval_sec, output_dir, speech_speed=None):
        ok, msg = batch_svc.save_scheduler_settings(
            bool(enabled),
            interval_sec,
            str(output_dir or ""),
            speech_speed=speech_speed,
        )
        snap = batch_svc.get_snapshot()
        return (
            _render_action_feedback(ok, msg),
            _render_batch_dashboard_html(snap),
            _format_batch_records_rows(snap),
        )

    def on_change_batch_speech_speed(speech_speed):
        ok, msg = batch_svc.set_speech_speed(str(speech_speed or DEFAULT_SPEECH_SPEED))
        snap = batch_svc.get_snapshot()
        return (
            _render_action_feedback(ok, msg),
            _render_batch_dashboard_html(snap),
        )

    def on_start_batch_scheduler():
        ok, msg = batch_svc.start_scheduler()
        snap = batch_svc.get_snapshot()
        return (
            _render_action_feedback(ok, msg),
            _render_batch_dashboard_html(snap),
            _format_batch_records_rows(snap),
        )

    def on_stop_batch_scheduler():
        ok, msg = batch_svc.stop_scheduler()
        snap = batch_svc.get_snapshot()
        return (
            _render_action_feedback(ok, msg),
            _render_batch_dashboard_html(snap),
            _format_batch_records_rows(snap),
        )

    def on_trigger_batch_scan():
        ok, msg = batch_svc.trigger_manual_scan(wait=False)
        snap = batch_svc.get_snapshot()
        return (
            _render_action_feedback(ok, msg),
            _render_batch_dashboard_html(snap),
            _format_batch_records_rows(snap),
        )

    def on_refresh_batch_status(current_batch_voice=None):
        snap = batch_svc.get_snapshot()
        sched = snap.get("scheduler_config", {}) or {}
        cur_speed = str(sched.get("speech_speed", DEFAULT_SPEECH_SPEED) or DEFAULT_SPEECH_SPEED)
        if cur_speed not in SPEECH_SPEED_PRESETS:
            cur_speed = DEFAULT_SPEECH_SPEED
        return (
            _render_batch_dashboard_html(snap),
            snap["watch_rules_rows"],
            _format_batch_records_rows(snap),
            _batch_voice_dropdown_update(current_batch_voice),
            gr.update(value=cur_speed),
        )

    def on_add_batch_rule(watch_dir, voice_name):
        ok, msg = batch_svc.add_or_update_rule(str(watch_dir or ""), str(voice_name or ""))
        snap = batch_svc.get_snapshot()
        return (
            _render_action_feedback(ok, msg),
            snap["watch_rules_rows"],
            _render_batch_dashboard_html(snap),
        )

    def on_remove_batch_rule(watch_dir):
        ok, msg = batch_svc.delete_rule(str(watch_dir or ""))
        snap = batch_svc.get_snapshot()
        return (
            _render_action_feedback(ok, msg),
            snap["watch_rules_rows"],
            _render_batch_dashboard_html(snap),
        )

    def on_select_batch_rule(evt: gr.SelectData):
        if evt is None or evt.index is None:
            return gr.update(), gr.update()
        row_idx = evt.index[0] if isinstance(evt.index, (list, tuple)) else evt.index
        snap = batch_svc.get_snapshot()
        rows = snap.get("watch_rules_rows", [])
        if not isinstance(row_idx, int) or row_idx < 0 or row_idx >= len(rows):
            return gr.update(), gr.update()
        selected_dir, selected_voice = rows[row_idx][0], rows[row_idx][1]
        valid_names = snap.get("voice_names", [])
        voice_update = gr.update(value=selected_voice) if selected_voice in valid_names else gr.update()
        return selected_dir, voice_update

    initial_choices = vm.get_dropdown_choices()
    initial_voice_id = initial_choices[0][1] if initial_choices else None
    initial_preview = _voice_preview_path(initial_voice_id)
    initial_raw_paths = cm.get_raw_paths()
    initial_batch_voice_names = init_batch_snapshot.get("voice_names", [])
    initial_batch_voice = initial_batch_voice_names[0] if initial_batch_voice_names else None
    initial_batch_output_dir = str(init_sched_cfg.get("output_dir", "") or cm.get_resolved_paths()["output_dir"])
    initial_batch_speech_speed = str(init_sched_cfg.get("speech_speed", DEFAULT_SPEECH_SPEED) or DEFAULT_SPEECH_SPEED)
    if initial_batch_speech_speed not in SPEECH_SPEED_PRESETS:
        initial_batch_speech_speed = DEFAULT_SPEECH_SPEED

    with gr.Blocks(title="IndexTTS 智能配音工作台", css=CUSTOM_CSS, theme=gr.themes.Soft()) as demo:
        gr.HTML(
            """
            <div class="app-header">
                <h1>🎙️ IndexTTS 智能配音工作台</h1>
                <p>三步完成配音：选择已保存音色 → 输入或上传文本 → 一键解析并生成语音（所有路径与音色均持久化保存）</p>
            </div>
            """
        )

        with gr.Tabs():
            # ==================== Tab 1: 语音生成 ====================
            with gr.Tab("🎧 语音生成"):
                with gr.Row():
                    with gr.Column(scale=5):
                        gr.Markdown("### ① 选择参考音色")
                        with gr.Row():
                            voice_dropdown = gr.Dropdown(
                                label="已保存音色列表（重启自动加载）",
                                choices=initial_choices,
                                value=initial_voice_id,
                                interactive=True,
                                scale=4,
                            )
                            refresh_voices_btn = gr.Button("🔄 刷新", scale=1)

                        voice_preview = gr.Audio(
                            label="所选音色试听",
                            value=initial_preview,
                            interactive=False,
                            type="filepath",
                        )

                        with gr.Accordion("➕ 快速上传并保存新音色（支持音频或视频自动提取）", open=False):
                            gr.HTML(value=UPLOAD_SCOPE_HTML)
                            quick_media = gr.File(
                                label="上传参考音频或参考视频（支持 MP3/WAV/MP4 等音视频）",
                                type="filepath",
                            )
                            with gr.Row():
                                quick_name = gr.Textbox(label="音色名称", placeholder="例如：新闻男声 / 温柔女声")
                                quick_desc = gr.Textbox(label="备注（可选）", placeholder="例如：适合课程讲解")
                            quick_save_btn = gr.Button("💾 保存到音色库并选中", variant="secondary")
                            quick_save_status = gr.HTML("")

                        gr.Markdown("### ② 输入文字或上传文本文件")
                        text_file_upload = gr.File(
                            label="上传文本文件自动解析（支持 .txt / .md / .docx / .srt）",
                            file_types=[".txt", ".md", ".docx", ".srt", ".csv"],
                            type="filepath",
                        )
                        text_input = gr.TextArea(
                            label="待合成文本内容（支持中英文混合与拼音纠音）",
                            placeholder="在这里直接输入要朗读的文字，或点击上方上传文本文件自动解析...",
                            lines=7,
                        )
                        with gr.Row():
                            task_label_input = gr.Textbox(
                                label="输出文件标签（可选）",
                                placeholder="例如：第一章开场白",
                                scale=3,
                            )
                            preview_parse_btn = gr.Button("🔍 预览分句解析", scale=1)
                        speed_mode_radio = gr.Radio(
                            choices=[
                                "⚡ 极速模式（推荐，缓存音色 + 单束采样，提速约 2~3 倍）",
                                "🎯 精细模式（3 束搜索，耗时更长）",
                            ],
                            value="⚡ 极速模式（推荐，缓存音色 + 单束采样，提速约 2~3 倍）",
                            label="推理速度模式",
                        )
                        parse_preview_md = gr.Markdown("")

                        generate_btn = gr.Button("🚀 一键解析并生成语音", variant="primary", size="lg")

                    with gr.Column(scale=5):
                        gr.Markdown("### ③ 生成结果与文件落盘")
                        output_audio = gr.Audio(
                            label="最终合成语音（可在线试听与下载）",
                            type="filepath",
                            interactive=False,
                        )
                        generate_status_md = gr.Markdown(
                            "准备就绪。选择音色并输入文本后点击 **一键解析并生成语音**。"
                        )
                        paths_banner = gr.HTML(value=_format_paths_summary())

                        gr.Markdown("### 📂 最近生成的音频记录")
                        recent_outputs_table = gr.Dataframe(
                            headers=["文件名", "大小", "生成时间", "完整路径"],
                            value=svc.list_recent_outputs(),
                            interactive=False,
                            wrap=True,
                        )

            # ==================== Tab 2: 音色参考库管理 ====================
            with gr.Tab("🎤 音色参考库管理"):
                gr.Markdown(
                    "上传一次参考音频或参考视频（自动提取 24kHz 人声音频），永久保存在音色库中，下次打开程序直接选用。"
                )
                with gr.Row():
                    with gr.Column(scale=4):
                        gr.Markdown("#### 新增音色")
                        gr.HTML(value=UPLOAD_SCOPE_HTML)
                        lib_media_file = gr.File(
                            label="上传参考音频或参考视频（支持 MP3/WAV/MP4 等音视频）",
                            type="filepath",
                        )
                        lib_voice_name = gr.Textbox(label="音色名称", placeholder="请输入易于识别的音色名称")
                        lib_voice_desc = gr.Textbox(label="音色备注（可选）", placeholder="例如：沉稳男声、解说风格")
                        lib_save_btn = gr.Button("💾 保存到音色库", variant="primary")
                        lib_status_md = gr.HTML("")

                    with gr.Column(scale=6):
                        gr.Markdown("#### 已保存音色列表")
                        voice_table = gr.Dataframe(
                            headers=["ID", "音色名称", "时长", "备注", "文件名", "创建时间"],
                            value=vm.get_table_rows(),
                            interactive=False,
                            wrap=True,
                        )
                        with gr.Row():
                            manage_voice_dropdown = gr.Dropdown(
                                label="选择音色进行试听或删除",
                                choices=initial_choices,
                                value=initial_voice_id,
                                interactive=True,
                                scale=3,
                            )
                            delete_voice_btn = gr.Button("🗑️ 删除所选音色", variant="stop", scale=1)
                        manage_voice_preview = gr.Audio(
                            label="试听所选音色",
                            value=initial_preview,
                            interactive=False,
                            type="filepath",
                        )

            # ==================== Tab 3: 路径与系统配置 ====================
            with gr.Tab("⚙️ 路径与系统配置"):
                gr.Markdown(
                    "在此配置输入文件、中间过程分段音频、最终输出音频和音色库的保存路径。支持相对路径（相对于项目根目录）或绝对路径（如 `D:\\tts_data\\outputs`），保存后永久生效。"
                )
                cfg_input_dir = gr.Textbox(
                    label="输入文件保存路径（保存输入的文本与上传文件副本）",
                    value=initial_raw_paths["input_dir"],
                )
                cfg_intermediate_dir = gr.Textbox(
                    label="中间过程音频保存路径（保存每次分句合成的中间 WAV 与任务元数据）",
                    value=initial_raw_paths["intermediate_dir"],
                )
                cfg_output_dir = gr.Textbox(
                    label="最终输出音频保存路径（保存拼接后的完整 WAV 音频）",
                    value=initial_raw_paths["output_dir"],
                )
                cfg_voice_dir = gr.Textbox(
                    label="音色参考库保存路径（保存持久化参考音色与 voices.json）",
                    value=initial_raw_paths["voice_library_dir"],
                )
                with gr.Row():
                    save_cfg_btn = gr.Button("💾 保存路径配置（重启后依然生效）", variant="primary")
                    reset_cfg_btn = gr.Button("↩️ 恢复默认路径", variant="secondary")
                cfg_status_md = gr.Markdown("")
                cfg_summary_html = gr.HTML(value=_format_paths_summary())

            # ==================== Tab 4: 自动批量转语音（自动化控制面板） ====================
            with gr.Tab("🤖 自动批量转语音"):
                # 1. 顶部 4 张 KPI 实时状态卡片
                batch_kpi_html = gr.HTML(value=_render_batch_dashboard_html(init_batch_snapshot))

                # 2. 顶部快捷控制工具栏 + 护栏提示条
                with gr.Row():
                    batch_start_btn = gr.Button("▶️ 启动事件监听", variant="primary")
                    batch_stop_btn = gr.Button("⏹️ 停止监听", variant="stop")
                    batch_scan_once_btn = gr.Button("⚡ 立即扫描一次", variant="secondary")
                    batch_refresh_btn = gr.Button("🔄 刷新控制台", variant="secondary")

                batch_action_status_html = gr.HTML("")
                gr.HTML(value=BATCH_GUARD_BAR_HTML)

                # 3. 下方两栏清晰分区
                with gr.Row():
                    with gr.Column(scale=4):
                        gr.Markdown("### 🎚️ 批量朗读语速（保真不变调 · 切换即保存）")
                        batch_speech_speed_radio = gr.Radio(
                            label="选择批量转语音输出语速档位（自动持久化至 application.properties）",
                            choices=BATCH_SPEECH_SPEED_CHOICES,
                            value=initial_batch_speech_speed,
                            interactive=True,
                        )

                        gr.Markdown("### 📁 监听目录 ↔ 音色映射配置")
                        batch_watch_dir_input = gr.Textbox(
                            label="监听目录路径",
                            placeholder="例如：D:\\tts_tasks\\chapter_01（必须是已存在的目录）",
                        )
                        batch_voice_dropdown = gr.Dropdown(
                            label="绑定音色（来自音色参考库，实时同步新增/删除）",
                            choices=initial_batch_voice_names,
                            value=initial_batch_voice,
                            interactive=True,
                        )
                        with gr.Row():
                            batch_add_rule_btn = gr.Button("➕ 添加/更新目录映射", variant="primary")
                            batch_remove_rule_btn = gr.Button("🗑️ 移除目录映射", variant="stop")

                        batch_rule_status_html = gr.HTML("")
                        gr.Markdown("#### 📋 已配置目录映射（点击行回填编辑或移除）")
                        batch_rules_table = gr.Dataframe(
                            headers=["监听目录路径", "绑定音色"],
                            value=init_batch_snapshot.get("watch_rules_rows", []),
                            interactive=False,
                            wrap=True,
                        )

                        with gr.Accordion("⚙️ 基础参数配置（启停开关 / 输出目录 / 兜底间隔）", open=False):
                            batch_enabled_cb = gr.Checkbox(
                                label="启用自动监听服务（勾选保存后可启动事件驱动监听）",
                                value=bool(init_sched_cfg.get("enabled", False)),
                            )
                            batch_output_dir_tb = gr.Textbox(
                                label="输出音频目录（批量合成 WAV 统一保存位置）",
                                value=initial_batch_output_dir,
                                placeholder="例如：D:\\tts_data\\batch_outputs",
                            )
                            batch_interval_num = gr.Number(
                                label="兜底间隔（秒，轮询兼容模式使用）",
                                value=float(init_sched_cfg.get("interval_sec", 10.0)),
                                precision=1,
                            )
                            batch_save_cfg_btn = gr.Button("💾 保存配置", variant="primary")

                    with gr.Column(scale=6):
                        gr.Markdown("### 📋 任务执行与过滤明细控制表（最新倒序 · 覆盖已完成 / 已过滤 / 失败）")
                        batch_records_table = gr.Dataframe(
                            headers=["时间", "文件名", "状态", "大小/字数", "绑定音色", "详情 / 过滤或失败原因"],
                            value=_format_batch_records_rows(init_batch_snapshot),
                            interactive=False,
                            wrap=True,
                        )

        # ==================== Event Wiring ====================
        voice_dropdown.change(on_select_voice, inputs=[voice_dropdown], outputs=[voice_preview])
        manage_voice_dropdown.change(on_select_voice, inputs=[manage_voice_dropdown], outputs=[manage_voice_preview])

        refresh_voices_btn.click(
            on_refresh_voices,
            inputs=[voice_dropdown, batch_voice_dropdown],
            outputs=[
                voice_dropdown,
                voice_preview,
                voice_table,
                manage_voice_dropdown,
                manage_voice_preview,
                batch_voice_dropdown,
            ],
        )

        text_file_upload.change(
            on_upload_text_file,
            inputs=[text_file_upload],
            outputs=[text_input, parse_preview_md],
        )

        preview_parse_btn.click(
            on_preview_parse,
            inputs=[text_input],
            outputs=[parse_preview_md],
        )

        quick_media.upload(
            on_precheck_media,
            inputs=[quick_media],
            outputs=[quick_save_status],
        )
        quick_media.clear(
            lambda: "",
            inputs=[],
            outputs=[quick_save_status],
        )

        lib_media_file.upload(
            on_precheck_media,
            inputs=[lib_media_file],
            outputs=[lib_status_md],
        )
        lib_media_file.clear(
            lambda: "",
            inputs=[],
            outputs=[lib_status_md],
        )

        quick_save_btn.click(
            on_add_voice,
            inputs=[quick_media, quick_name, quick_desc],
            outputs=[
                quick_save_status,
                voice_dropdown,
                voice_preview,
                manage_voice_dropdown,
                manage_voice_preview,
                voice_table,
                quick_name,
                quick_desc,
                quick_media,
                batch_voice_dropdown,
            ],
        )

        lib_save_btn.click(
            on_add_voice,
            inputs=[lib_media_file, lib_voice_name, lib_voice_desc],
            outputs=[
                lib_status_md,
                voice_dropdown,
                voice_preview,
                manage_voice_dropdown,
                manage_voice_preview,
                voice_table,
                lib_voice_name,
                lib_voice_desc,
                lib_media_file,
                batch_voice_dropdown,
            ],
        )

        delete_voice_btn.click(
            on_delete_voice,
            inputs=[manage_voice_dropdown],
            outputs=[
                lib_status_md,
                voice_dropdown,
                voice_preview,
                manage_voice_dropdown,
                manage_voice_preview,
                voice_table,
                batch_voice_dropdown,
            ],
        )

        generate_btn.click(
            on_generate,
            inputs=[voice_dropdown, text_input, text_file_upload, task_label_input, speed_mode_radio],
            outputs=[output_audio, generate_status_md, recent_outputs_table],
        )

        save_cfg_btn.click(
            on_save_paths,
            inputs=[cfg_input_dir, cfg_output_dir, cfg_intermediate_dir, cfg_voice_dir],
            outputs=[
                cfg_status_md,
                cfg_summary_html,
                cfg_input_dir,
                cfg_output_dir,
                cfg_intermediate_dir,
                cfg_voice_dir,
                voice_dropdown,
                voice_preview,
                manage_voice_dropdown,
                manage_voice_preview,
                voice_table,
                recent_outputs_table,
                batch_voice_dropdown,
            ],
        ).then(
            lambda: _format_paths_summary(),
            inputs=[],
            outputs=[paths_banner],
        )

        reset_cfg_btn.click(
            on_reset_paths,
            inputs=[],
            outputs=[
                cfg_status_md,
                cfg_summary_html,
                cfg_input_dir,
                cfg_output_dir,
                cfg_intermediate_dir,
                cfg_voice_dir,
                voice_dropdown,
                voice_preview,
                manage_voice_dropdown,
                manage_voice_preview,
                voice_table,
                recent_outputs_table,
                batch_voice_dropdown,
            ],
        ).then(
            lambda: _format_paths_summary(),
            inputs=[],
            outputs=[paths_banner],
        )

        # ==================== Tab 4 Event Wiring ====================
        batch_speech_speed_radio.change(
            on_change_batch_speech_speed,
            inputs=[batch_speech_speed_radio],
            outputs=[batch_action_status_html, batch_kpi_html],
        )

        batch_save_cfg_btn.click(
            on_save_batch_config,
            inputs=[batch_enabled_cb, batch_interval_num, batch_output_dir_tb, batch_speech_speed_radio],
            outputs=[batch_action_status_html, batch_kpi_html, batch_records_table],
        )

        batch_start_btn.click(
            on_start_batch_scheduler,
            inputs=[],
            outputs=[batch_action_status_html, batch_kpi_html, batch_records_table],
        )

        batch_stop_btn.click(
            on_stop_batch_scheduler,
            inputs=[],
            outputs=[batch_action_status_html, batch_kpi_html, batch_records_table],
        )

        batch_scan_once_btn.click(
            on_trigger_batch_scan,
            inputs=[],
            outputs=[batch_action_status_html, batch_kpi_html, batch_records_table],
        )

        batch_refresh_btn.click(
            on_refresh_batch_status,
            inputs=[batch_voice_dropdown],
            outputs=[
                batch_kpi_html,
                batch_rules_table,
                batch_records_table,
                batch_voice_dropdown,
                batch_speech_speed_radio,
            ],
        )

        batch_add_rule_btn.click(
            on_add_batch_rule,
            inputs=[batch_watch_dir_input, batch_voice_dropdown],
            outputs=[batch_rule_status_html, batch_rules_table, batch_kpi_html],
        )

        batch_remove_rule_btn.click(
            on_remove_batch_rule,
            inputs=[batch_watch_dir_input],
            outputs=[batch_rule_status_html, batch_rules_table, batch_kpi_html],
        )

        batch_rules_table.select(
            on_select_batch_rule,
            inputs=[],
            outputs=[batch_watch_dir_input, batch_voice_dropdown],
        )

    demo.batch_service = batch_svc
    return demo


if __name__ == "__main__":
    demo = build_demo()
    port = int(os.environ.get("INDEXTTS_PORT", str(webui_port_infer_tts)))
    allowed_paths = [current_dir]
    for drive in ("C:/", "D:/", "E:/", "F:/"):
        if os.path.exists(drive):
            allowed_paths.append(drive)
    demo.queue(20)
    try:
        demo.launch(
            server_name=webui_host,
            server_port=port,
            allowed_paths=allowed_paths,
        )
    finally:
        batch_svc = getattr(demo, "batch_service", None)
        if batch_svc is not None:
            batch_svc.stop_scheduler()
