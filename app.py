"""Local Gradio application for machining evidence and teaching-cell NC output."""
import base64
import html
from pathlib import Path
from urllib.parse import quote
import gradio as gr
import httpx
from src.model_settings import explain, select_settings, use_settings
from src.generation.pipeline import chat as model_chat
from src.retrieval.rerank import rerank
from src.retrieval.store import config, vectors
from src.generation.pipeline import ask, answer_text
from src.nc.turning import Setup
from nc_job import export
from src.retrieval.store import ROOT

PDFS = ROOT / "data/raw_pdfs"
EXAMPLES = ROOT / "examples"


ASSETS = ROOT / "assets"
EMPTY_EVIDENCE = '<p class="evidence-empty">提问后，在这里查看引用片段并打开 PDF 原页。</p>'


def question_error(message):
    notice = f'<div role="alert" class="query-notice">{html.escape(message)}</div>'
    return gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip(), notice


def respond(question, history, messages, settings=None):
    if not question or not question.strip() or len(question.strip()) > 2000:
        return question_error("请输入 1～2000 字的问题，再点击查询。")
    try:
        with use_settings(settings):
            result = ask(question, history)
    except Exception as exc:
        return question_error(explain(exc))
    text = answer_text(result)
    sources = []
    for key, ref in result["citations"].items():
        name = Path(ref["source"]).name
        page = int(ref["page"])
        url = "/gradio_api/file=" + quote(str(PDFS/name)) + f"#page={page}"
        sources.append(f'<details><summary>[{key}] {html.escape(name)} · 第 {page} 页</summary>'
                       f'<a href="{url}" target="_blank">打开 PDF 原页</a><pre>{html.escape(ref["text"])}</pre></details>')
    turns = (history + [{"问题":result["standalone"], "答案":text}])[-3:]
    messages = list(messages or []) + [{"role":"user","content":question},{"role":"assistant","content":text}]
    return "", turns, messages, "".join(sources) or '<p class="evidence-empty">本次回答没有可引用的资料。</p>', result, ""


def generate(dxf, config_text, settings=None):
    try:
        with use_settings(settings):
            path = export(Path(dxf) if dxf else EXAMPLES/"两阶外圆.dxf", Setup.model_validate_json(config_text),ROOT/"output/jobs")
    except Exception as exc:
        raise gr.Error(str(exc) if isinstance(exc,ValueError) else explain(exc)) from None
    return str(path/"O0701.nc"),str(path/"工序卡.json")


def apply_settings(previous, *fields):
    try:
        values = select_settings(config(), previous, *fields)
    except ValueError as exc:
        raise gr.Error(str(exc)) from None
    return values, "", "", f"已应用到本会话。生成模型：{values['USTC_MODEL']}；重排序模型：{values['RERANK_MODEL']}。"


def check_services(previous, *fields):
    try:
        values = select_settings(config(), previous, *fields)
    except ValueError as exc:
        raise gr.Error(str(exc)) from None
    results = []
    with use_settings(values), httpx.Client(timeout=12) as client:
        checks = [
            ("向量检索", lambda: vectors(client, config(), ["连接测试"])),
            ("重排序", lambda: rerank("车削", [{"source":"测试", "page":1, "text":"车削工序"}], 1)),
            ("生成", lambda: model_chat([{"role":"user","content":"Return a JSON object with the key ok."}])),
        ]
        for label, check in checks:
            try:
                if not check():
                    raise ValueError("empty response")
                results.append(label + "：通过")
            except Exception as exc:
                results.append(label + "：" + explain(exc))
    return "\n".join(results)


def create_app():
    shaft = base64.b64encode((ASSETS / "shaft.png").read_bytes()).decode("ascii")
    with gr.Blocks(title="车削工艺助手", analytics_enabled=False) as ui:
        gr.HTML(f'''<header class="mast"><div><span class="brand">CRAFT RAG</span>
            <h1>车削工艺助手</h1><p>查询工艺依据，核对参数，生成外圆车削工单。</p></div>
            <img alt="两阶外圆样件，直径 30 和 31 毫米" src="data:image/png;base64,{shaft}"></header>''')
        settings = gr.State({})
        defaults = config()
        with gr.Tabs(elem_id="workspace-tabs"):
            with gr.Tab("工艺问答"):
                state = gr.State([])
                with gr.Row(elem_classes="bench-row"):
                    with gr.Column(scale=2, elem_classes="work-card"):
                        with gr.Row():
                            gr.Markdown("## 工艺对话")
                            clear = gr.Button("新会话", size="sm", scale=0, min_width=84)
                        chat = gr.Chatbot(show_label=False, height=275, buttons=["copy"],
                                          placeholder="输入工艺问题，或从下方示例开始。")
                        q = gr.Textbox(label="问题或追问", placeholder="例如：传动轴粗车与精车分别使用哪台机床？",
                                       max_lines=4)
                        notice = gr.HTML(elem_id="query-notice")
                        submit = gr.Button("查询工艺依据", variant="primary")
                    with gr.Column(scale=1, elem_classes="work-card"):
                        gr.Markdown("## 引用原文")
                        evidence = gr.HTML(EMPTY_EVIDENCE, elem_id="evidence")
                        details = gr.JSON(label="结构化结果", open=False)
                        gr.Examples(examples=["论文中的传动轴，粗车和精车分别用哪台机床？",
                                             "只有 MC6025 这个牌号，能唯一确定每转进给量吗？"],
                                    inputs=q, label="试试这些问题")
                outputs = [q, state, chat, evidence, details, notice]
                gr.on(triggers=[q.submit, submit.click], fn=respond, inputs=[q, state, chat, settings],
                      outputs=outputs, api_name="ask", show_progress="minimal")
                clear.click(lambda: ("", [], [], EMPTY_EVIDENCE, None, ""), outputs=outputs)
            with gr.Tab("外圆 NC 工单"):
                with gr.Row(elem_classes="bench-row"):
                    with gr.Column(scale=2, elem_classes="work-card"):
                        gr.Markdown("## 图纸与工单")
                        drawing = gr.File(label="毫米 DXF · 留空使用两阶外圆样件", file_types=[".dxf"])
                        setup = gr.Textbox(label="工单配置 · JSON", lines=8,
                                           value=(EXAMPLES / "教学工单.json").read_text())
                        button = gr.Button("生成并校验程序", variant="primary")
                    with gr.Column(scale=1, elem_classes="work-card"):
                        gr.Markdown("## 生成文件")
                        code = gr.File(label="数控程序 · NC", interactive=False)
                        card = gr.File(label="工序卡与原文依据 · JSON", interactive=False)
                        gr.Markdown("**教学工位**　Haas 两轴外圆车削，毫米直径编程，G54 端面零点，T0101。"
                                    "图纸使用 TURN_PROFILE 开放轮廓。程序通过二维轨迹回放后可供下载，实际装夹与控制器需另行复核。")
                button.click(generate, [drawing, setup, settings], [code, card], api_name="generate")
            with gr.Tab("模型设置"):
                gr.Markdown("## 模型与 API 设置\n配置仅用于当前网页会话，刷新后恢复本机默认值。密钥留空可沿用同一地址的已有密钥。")
                with gr.Row(elem_classes="bench-row"):
                    with gr.Column(elem_classes="work-card"):
                        gr.Markdown("## 生成服务")
                        base = gr.Textbox(label="API 基础地址", value=defaults.get("USTC_API_BASE"))
                        model = gr.Textbox(label="生成模型", value=defaults.get("USTC_MODEL"))
                        key = gr.Textbox(label="生成 API Key", type="password")
                        preset = gr.Button("填入硅基流动备用模型")
                    with gr.Column(elem_classes="work-card"):
                        gr.Markdown("## 检索服务")
                        search_base = gr.Textbox(label="向量与重排序 API 基础地址", value=defaults.get("SILICONFLOW_API_BASE"))
                        gr.Textbox(label="向量模型 · 与现有索引一致", value=defaults.get("EMBED_MODEL"), interactive=False)
                        ranker = gr.Textbox(label="重排序模型", value=defaults.get("RERANK_MODEL"))
                        search_key = gr.Textbox(label="检索 API Key", type="password")
                fields = [settings, base, model, key, search_base, ranker, search_key]
                with gr.Row():
                    test = gr.Button("测试当前填写的接口")
                    apply = gr.Button("应用到本会话", variant="primary")
                status = gr.Textbox(label="设置与检测结果", interactive=False)
                preset.click(lambda: (defaults["SILICONFLOW_API_BASE"], "Qwen/Qwen2.5-7B-Instruct", "",
                                      "已填入备用模型，点击「应用到本会话」后生效。"),
                             outputs=[base, model, key, status], api_name=False)
                apply.click(apply_settings, fields, [settings, key, search_key, status], api_name=False)
                test.click(check_services, fields, status, api_name=False)
    return ui


def launch(port=None):
    theme = gr.themes.Soft(primary_hue="teal", neutral_hue="slate", font=["system-ui", "sans-serif"]).set(
        body_background_fill="#f1f4f2", block_background_fill="white", border_color_primary="#d4ded9",
        button_primary_background_fill="#17675e", button_primary_background_fill_hover="#10564e",
        button_primary_text_color="white")
    create_app().launch(server_name="127.0.0.1", server_port=port, allowed_paths=[str(PDFS)],
                        share=False, theme=theme, css_paths=[ASSETS / "workbench.css"], footer_links=[])


if __name__ == "__main__":
    launch()
