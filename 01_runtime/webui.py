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
"""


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


def build_demo(
    config_manager: Optional[ConfigManager] = None,
    voice_library: Optional[VoiceLibraryManager] = None,
    synthesis_service: Optional[SynthesisService] = None,
) -> gr.Blocks:
    cm = config_manager or ConfigManager()
    vm = voice_library or VoiceLibraryManager(cm)
    svc = synthesis_service or SynthesisService(cm, vm)
    infer_lock = threading.Lock()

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

    def _voice_preview_path(voice_id: Optional[str]) -> Optional[str]:
        if not voice_id:
            return None
        p = vm.get_voice_audio_path(voice_id)
        return str(p) if p else None

    def _format_paths_summary() -> str:
        resolved = cm.get_resolved_paths()
        return (
            f"<div class='status-box'>"
            f"<b>当前生效目录（配置文件：<code>{cm.config_path}</code>）</b><br>"
            f"• 输入文件保存目录：<code>{resolved['input_dir']}</code><br>"
            f"• 中间过程音频目录：<code>{resolved['intermediate_dir']}</code><br>"
            f"• 最终输出音频目录：<code>{resolved['output_dir']}</code><br>"
            f"• 音色参考库目录：<code>{resolved['voice_library_dir']}</code>"
            f"</div>"
        )

    def on_select_voice(voice_id):
        return _voice_preview_path(voice_id)

    def on_refresh_voices(current_id):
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
            )

        gr.Info(res.title)
        selected_id = res.profile.id if res.profile else None
        dd_main = _voice_dropdown_update(selected_id)
        dd_manage = _voice_dropdown_update(selected_id)
        preview = _voice_preview_path(selected_id)
        rows = vm.get_table_rows()
        return status_html, dd_main, preview, dd_manage, preview, rows, "", "", None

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
        )

    def on_reset_paths():
        ok, msg, raw = cm.reset_defaults()
        return on_save_paths(
            raw["input_dir"],
            raw["output_dir"],
            raw["intermediate_dir"],
            raw["voice_library_dir"],
        )

    initial_choices = vm.get_dropdown_choices()
    initial_voice_id = initial_choices[0][1] if initial_choices else None
    initial_preview = _voice_preview_path(initial_voice_id)
    initial_raw_paths = cm.get_raw_paths()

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

        # ==================== Event Wiring ====================
        voice_dropdown.change(on_select_voice, inputs=[voice_dropdown], outputs=[voice_preview])
        manage_voice_dropdown.change(on_select_voice, inputs=[manage_voice_dropdown], outputs=[manage_voice_preview])

        refresh_voices_btn.click(
            on_refresh_voices,
            inputs=[voice_dropdown],
            outputs=[voice_dropdown, voice_preview, voice_table, manage_voice_dropdown, manage_voice_preview],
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
            ],
        ).then(
            lambda: _format_paths_summary(),
            inputs=[],
            outputs=[paths_banner],
        )

    return demo


if __name__ == "__main__":
    demo = build_demo()
    port = int(os.environ.get("INDEXTTS_PORT", str(webui_port_infer_tts)))
    allowed_paths = [current_dir]
    for drive in ("C:/", "D:/", "E:/", "F:/"):
        if os.path.exists(drive):
            allowed_paths.append(drive)
    demo.queue(20)
    demo.launch(
        server_name=webui_host,
        server_port=port,
        allowed_paths=allowed_paths,
    )
