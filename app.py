"""Local Gradio workbench for machining RAG Q&A, KB management, NC output, and model settings."""
import base64
import html
import json
import shutil
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import quote

import gradio as gr
import httpx

from ingest import add_pdf, preview_pdf, remove_source
from nc_job import export
from src.generation.pipeline import answer_markdown, answer_text, ask, chat as model_chat
from src.model_settings import explain, select_settings, use_settings
from src.nc.turning import Setup
from src.retrieval.chunks import parse_page_spec
from src.retrieval.rerank import rerank
from src.retrieval.store import ROOT, config, library_summary, vectors

PDFS = ROOT / "data/raw_pdfs"
EXAMPLES = ROOT / "examples"
ASSETS = ROOT / "assets"

EMPTY_EVIDENCE = '<p class="evidence-empty">提问后，在这里查看带页码定位的引用片段，并点击打开原 PDF 对应页。</p>'
EMPTY_TRACE = '<p class="evidence-empty">提交问题后，这里将展示多轮查询改写结果、检索候选排名（BM25 / 向量 / RRF / 重排）及各阶段耗时。</p>'
EMPTY_PREVIEW = '<p class="evidence-empty">上传工艺 PDF 后，点击「解析预览」可即时核对文字块与表格抽取结果，点击「增量解析并入库」可写入知识库。</p>'
EMPTY_SVG = '<p class="evidence-empty">选择内置样件或上传 DXF 轮廓后，点击「校验参数并生成 NC」即可在此实时查看二维零件轮廓与刀路轨迹。</p>'

MODE_CHOICES = [
    ("混合召回 + 重排序（推荐）", "rerank"),
    ("稠密 + BM25 混合（RRF）", "hybrid"),
    ("仅稠密向量（Dense）", "dense"),
    ("仅关键词（BM25 · 可离线）", "bm25"),
]

SAMPLE_CHOICES = [
    ("两阶外圆.dxf（单道精车教学样件）", "两阶外圆.dxf"),
    ("三阶外圆.dxf（三阶精车样件）", "三阶外圆.dxf"),
    ("深余量多刀阶梯轴.dxf（自动分层粗+精车演示）", "深余量多刀阶梯轴.dxf"),
    ("圆弧轮廓_拦截样例.dxf（安全防错演示）", "圆弧轮廓_拦截样例.dxf"),
    ("使用下方上传的自定义 DXF", "__upload__"),
]

JOB_PRESETS = {
    "S45C 碳钢 · 负角 MC6015 FP · 单道一般精加工": ("两阶外圆.dxf", "教学工单.json"),
    "S45C 碳钢 · 负角 MC6025 FP · 不稳定精加工（多刀粗+精车）": ("深余量多刀阶梯轴.dxf", "多刀工单_MC6025.json"),
    "SS400 软钢 · 7°正角 MC6015 FP · 一般精加工": ("两阶外圆.dxf", "软钢正角工单_SS400.json"),
}


def _format_pages(pages):
    if not pages:
        return "—"
    ranges = []
    start = prev = pages[0]
    for p in pages[1:]:
        if p == prev + 1:
            prev = p
        else:
            ranges.append(f"{start}" if start == prev else f"{start}–{prev}")
            start = prev = p
    ranges.append(f"{start}" if start == prev else f"{start}–{prev}")
    return ", ".join(ranges)


def _render_masthead(summary, model_name):
    shaft = base64.b64encode((ASSETS / "shaft.png").read_bytes()).decode("ascii")
    idx_label = "双索引（Chroma + BM25）" if summary["has_dense"] else "仅 BM25 索引"
    return f"""<header class="mast">
      <div>
        <span class="brand">CRAFT RAG · USTC</span>
        <h1>企业级车削工艺生成与溯源工作台</h1>
        <p>工艺手册智能解析、混合检索与重排序、防幻觉证据校验，以及外圆车削工单与二维刀路回放。</p>
        <div class="mast-pills">
          <span class="mast-pill">已入库 {len(summary['documents'])} 份文档 · {summary['total_pages']} 页</span>
          <span class="mast-pill">检索条目 {summary['total_chunks']}（表格行 {summary['table_rows']}）</span>
          <span class="mast-pill">{idx_label}</span>
          <span class="mast-pill">默认生成：{html.escape(model_name or '未配置')}</span>
        </div>
      </div>
      <img alt="两阶外圆样件，直径 30 和 31 毫米" src="data:image/png;base64,{shaft}">
    </header>"""


def _render_kb_panel(summary):
    idx_mode = "双索引" if summary["has_dense"] else "仅 BM25"
    kpis = f"""<div class="kpi-grid">
      <div class="kpi-box"><div class="kpi-label">已入库文档</div><div class="kpi-value">{len(summary['documents'])}</div><div class="kpi-sub">快照 {html.escape(summary['snapshot'] or '未建库')}</div></div>
      <div class="kpi-box"><div class="kpi-label">覆盖原页</div><div class="kpi-value">{summary['total_pages']}</div><div class="kpi-sub">按 PDF 封面起计</div></div>
      <div class="kpi-box"><div class="kpi-label">正文块</div><div class="kpi-value">{summary['text_chunks']}</div><div class="kpi-sub">500 字滑窗 / 75 字重叠</div></div>
      <div class="kpi-box"><div class="kpi-label">结构化表格行</div><div class="kpi-value">{summary['table_rows']}</div><div class="kpi-sub">带表头与页表行定位</div></div>
      <div class="kpi-box"><div class="kpi-label">索引模式</div><div class="kpi-value" style="font-size:17px">{idx_mode}</div><div class="kpi-sub">{html.escape(summary['model'] or '—')}</div></div>
    </div>"""
    if not summary["documents"]:
        table_html = '<p class="evidence-empty">当前知识库为空，请在右侧上传工艺 PDF 执行入库。</p>'
    else:
        rows = []
        for doc in summary["documents"]:
            rows.append(
                f"<tr><td><strong>{html.escape(doc['source'])}</strong></td>"
                f"<td>{doc['page_count']} 页（{html.escape(_format_pages(doc['pages']))}）</td>"
                f"<td>{doc['text_chunks']}</td>"
                f"<td>{doc['table_rows']}</td>"
                f"<td><strong>{doc['total_chunks']}</strong></td></tr>"
            )
        table_html = (
            '<table class="data-table"><thead><tr>'
            "<th>文档名称</th><th>收录页码</th><th>正文块</th><th>表格行</th><th>合计条目</th>"
            "</tr></thead><tbody>" + "".join(rows) + "</tbody></table>"
        )
    return kpis + table_html


def _render_trace(result):
    trace = result.get("trace") or {}
    sec = result.get("seconds") or {}
    mode_name = dict((v, k) for k, v in MODE_CHOICES).get(trace.get("mode"), trace.get("mode", ""))
    chips = [
        f'<span class="trace-chip">策略：{html.escape(str(mode_name))}</span>',
        f'<span class="trace-chip">总耗时：{sec.get("total", 0):.2f}s（改写 {sec.get("rewrite", 0):.2f}s · 检索 {sec.get("retrieve", 0):.2f}s · 生成 {sec.get("generate", 0):.2f}s）</span>',
        f'<span class="trace-chip">生成方式：{html.escape(str(result.get("method", "llm")))}</span>',
    ]
    if trace.get("gated_out"):
        chips.append(
            f'<span class="trace-chip warn">触发低分早退防线（最高 {trace.get("top_score")} &lt; 阈值 {trace.get("threshold")}）</span>'
        )
    rewritten_html = ""
    if result.get("standalone") and result.get("standalone") != result.get("question"):
        rewritten_html = (
            f'<div class="info-notice" style="margin-bottom:10px">'
            f'<strong>多轮查询改写：</strong>{html.escape(result["standalone"])}</div>'
        )
    cands = trace.get("candidates") or []
    if not cands:
        table = '<p class="evidence-empty">本次检索未返回候选条目。</p>'
    else:
        rows = []
        for c in cands:
            ranks = c.get("ranks") or {}
            bm_r = ranks.get("bm25", "—")
            dn_r = ranks.get("dense", "—")
            rrf_s = f"{c['rrf_score']:.4f}" if c.get("rrf_score") is not None else "—"
            if c.get("rerank_score") is not None:
                primary = f"{c['rerank_score']:.4f}"
            elif c.get("score") is not None:
                primary = f"BM25 {c['score']:.2f}"
            elif c.get("distance") is not None:
                primary = f"dist {c['distance']:.4f}"
            else:
                primary = "—"
            kind = "表格行" if c.get("kind") == "table_row" else "正文"
            loc = f"{Path(c['source']).name} p.{c['page']}"
            if c.get("row"):
                loc += f" r.{c['row']}"
            rows.append(
                f"<tr><td>[{c['ref']}]</td><td>{html.escape(loc)}</td><td>{kind}</td>"
                f"<td>{bm_r} / {dn_r}</td><td>{rrf_s}</td><td><strong>{primary}</strong></td></tr>"
            )
        table = (
            '<table class="data-table"><thead><tr>'
            "<th>编号</th><th>来源与位置</th><th>类型</th><th>BM25/向量名次</th><th>RRF</th><th>精排/主分</th>"
            "</tr></thead><tbody>" + "".join(rows) + "</tbody></table>"
        )
    return '<div class="trace-meta">' + "".join(chips) + "</div>" + rewritten_html + table


def question_error(message):
    notice = f'<div role="alert" class="query-notice">{html.escape(message)}</div>'
    return gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip(), notice


def respond(question, mode, history, messages, settings=None):
    if not question or not question.strip() or len(question.strip()) > 2000:
        return question_error("请输入 1～2000 字的问题，再点击查询。")
    try:
        with use_settings(settings):
            result = ask(question, history, mode=mode)
    except Exception as exc:
        msg = str(exc) if isinstance(exc, (ValueError, FileNotFoundError)) else explain(exc)
        return question_error(msg)
    text = answer_text(result)
    sources = []
    for key, ref in result["citations"].items():
        name = Path(ref["source"]).name
        page = int(ref["page"])
        loc_tag = f'<span class="loc-badge">表 {html.escape(str(ref["table"]))} 第 {ref["row"]} 行</span>' if ref.get("row") else '<span class="loc-badge">正文块</span>'
        pdf_path = PDFS / name
        link = (
            f'<a href="/gradio_api/file={quote(str(pdf_path))}#page={page}" target="_blank">打开 PDF 原页 →</a>'
            if pdf_path.is_file()
            else '<span style="font-size:12px;color:#64748b">（本地未找到同名原始 PDF）</span>'
        )
        sources.append(
            f'<details open><summary><span class="ref-badge">[{key}]</span>'
            f'{html.escape(name)} · 第 {page} 页{loc_tag}</summary>'
            f'{link}<pre>{html.escape(ref["text"])}</pre></details>'
        )
    turns = (history + [{"问题": result["standalone"], "答案": text}])[-3:]
    messages = list(messages or []) + [{"role": "user", "content": question}, {"role": "assistant", "content": text}]
    ev_html = "".join(sources) or '<p class="evidence-empty">本次回答未引用具体资料片段（已触发缺口提示或安全拒答）。</p>'
    return "", turns, messages, ev_html, _render_trace(result), result, ""


def export_qa(last_result):
    if not last_result:
        raise gr.Error("当前还没有可导出的问答结果，请先发起一次提问。")
    out_dir = ROOT / "output/exports"
    out_dir.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=out_dir, prefix="qa-", suffix=".md", encoding="utf-8", delete=False) as f:
        f.write(answer_markdown(last_result))
        return f.name


def refresh_kb():
    summary = library_summary()
    choices = [d["source"] for d in summary["documents"]]
    return (
        _render_masthead(summary, config().get("USTC_MODEL", "")),
        _render_kb_panel(summary),
        gr.update(choices=choices, value=choices[0] if choices else None),
    )


def handle_preview_pdf(pdf_file, page_spec):
    if not pdf_file:
        return '<div role="alert" class="query-notice">请先上传一份文本型工艺 PDF 文件。</div>', EMPTY_PREVIEW
    try:
        pages = parse_page_spec(page_spec)
        res = preview_pdf(Path(pdf_file), pages)
    except Exception as exc:
        return f'<div role="alert" class="query-notice">解析失败：{html.escape(str(exc))}</div>', EMPTY_PREVIEW
    chunks = res["chunks"]
    n_text = sum(c["kind"] == "text" for c in chunks)
    n_rows = sum(c["kind"] == "table_row" for c in chunks)
    warnings = [f"第 {p['page']} 页无文字层（疑似扫描件）" for p in res["pages"] if p.get("warnings")]
    warn_html = f'<div class="query-notice" style="margin-top:8px">{"；".join(warnings)}</div>' if warnings else ""
    notice = (
        f'<div class="info-notice">解析预览完成：共 <strong>{len(res["pages"])}</strong> 页，'
        f'提取 <strong>{n_text}</strong> 个正文块、<strong>{n_rows}</strong> 个结构化表格行（尚未写入索引）。</div>'
        + warn_html
    )
    sample_cards = []
    for idx, c in enumerate(chunks[:8], 1):
        tag = "表格行" if c["kind"] == "table_row" else "正文块"
        snippet = c["text"][:280] + ("…" if len(c["text"]) > 280 else "")
        sample_cards.append(
            f'<details{" open" if idx <= 2 else ""}><summary>[样例 {idx}] 第 {c["page"]} 页 · {tag} · {html.escape(c["section"])}</summary>'
            f'<pre>{html.escape(snippet)}</pre></details>'
        )
    if len(chunks) > 8:
        sample_cards.append(f'<p style="font-size:12px;color:#64748b">仅预览前 8 条，共 {len(chunks)} 条可入库。</p>')
    return notice, '<div id="evidence">' + ("".join(sample_cards) or EMPTY_PREVIEW) + "</div>"


def handle_ingest_pdf(pdf_file, page_spec, bm25_only, settings=None):
    if not pdf_file:
        notice = '<div role="alert" class="query-notice">请先上传一份文本型工艺 PDF 文件。</div>'
        return notice, gr.skip(), gr.skip(), gr.skip()
    src_path = Path(pdf_file)
    PDFS.mkdir(parents=True, exist_ok=True)
    target = PDFS / src_path.name
    if src_path.resolve() != target.resolve():
        shutil.copy2(src_path, target)
    try:
        pages = parse_page_spec(page_spec)
        with use_settings(settings):
            info = add_pdf(target, pages, dense=not bm25_only)
    except Exception as exc:
        msg = str(exc) if isinstance(exc, ValueError) else explain(exc)
        return f'<div role="alert" class="query-notice">入库失败：{html.escape(msg)}</div>', gr.skip(), gr.skip(), gr.skip()
    mode_desc = "BM25 稀疏索引" if bm25_only else "Chroma + BM25 双索引"
    notice = (
        f'<div class="info-notice">增量入库成功（{mode_desc}）：新增 <strong>{info["added_pages"]}</strong> 页 / '
        f'<strong>{info["added_chunks"]}</strong> 条，当前总条目 <strong>{info["total_chunks"]}</strong>'
        f'（快照 {html.escape(info["snapshot"])}）。</div>'
    )
    mast, panel, dropdown = refresh_kb()
    return notice, mast, panel, dropdown


def handle_remove_doc(source_name):
    if not source_name:
        return '<div role="alert" class="query-notice">请先选择要移除的文档。</div>', gr.skip(), gr.skip(), gr.skip()
    try:
        info = remove_source(source_name)
    except Exception as exc:
        return f'<div role="alert" class="query-notice">{html.escape(str(exc))}</div>', gr.skip(), gr.skip(), gr.skip()
    notice = (
        f'<div class="info-notice">已移除 <strong>{html.escape(source_name)}</strong>（减少 {info["removed_chunks"]} 条，'
        f'剩余 {info["total_chunks"]} 条，复用原有向量零额外调用）。</div>'
    )
    mast, panel, dropdown = refresh_kb()
    return notice, mast, panel, dropdown


def generate(sample_choice, dxf, config_text, nc_mode, settings=None):
    try:
        if sample_choice == "__upload__":
            if not dxf:
                raise ValueError("已选择自定义上传，请先上传毫米级 DXF 文件。")
            drawing_path = Path(dxf)
        else:
            drawing_path = EXAMPLES / sample_choice
        with use_settings(settings):
            path = export(drawing_path, Setup.model_validate_json(config_text), ROOT / "output/jobs", mode=nc_mode)
    except Exception as exc:
        raise gr.Error(str(exc) if isinstance(exc, ValueError) else explain(exc)) from None
    nc_text = (path / "O0701.nc").read_text(encoding="ascii")
    card_data = json.loads((path / "工序卡.json").read_text(encoding="utf-8"))
    svg_path = path / "刀路回放.svg"
    svg_html = svg_path.read_text(encoding="utf-8") if svg_path.exists() else EMPTY_SVG
    limits = card_data.get("matched_limits") or {}
    passes_detail = card_data.get("passes_detail") or []
    n_rough = sum(1 for p in passes_detail if p.get("stage") == "rough")
    n_fin = len(passes_detail) - n_rough
    lim_txt = (
        f" · 核对范围 vc={limits['vc_m_min'][0]}–{limits['vc_m_min'][1]} m/min，"
        f"f={limits['feed_mm_rev'][0]}–{limits['feed_mm_rev'][1]} mm/rev，"
        f"ap={limits['ap_mm'][0]}–{limits['ap_mm'][1]} mm"
        if limits
        else ""
    )
    ev_card = (
        f'<div class="info-notice"><strong>工艺依据已核对（粗车 {n_rough} 刀 / 精车 {n_fin} 刀）：</strong>'
        f'{html.escape(card_data["source"])} · 第 {card_data["page"]} 页 · 表 {html.escape(str(card_data["table"]))} 第 {card_data["row"]} 行'
        f'{html.escape(lim_txt)}<br>'
        f'<span style="font-size:12.5px">{html.escape(card_data["evidence"])}</span></div>'
    )
    code_html = f'<pre class="nc-preview-code">{html.escape(nc_text)}</pre>'
    return svg_html, ev_card, code_html, str(path / "O0701.nc"), str(path / "工序卡.json")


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
            ("重排序", lambda: rerank("车削", [{"source": "测试", "page": 1, "text": "车削工序"}], 1)),
            ("生成", lambda: model_chat([{"role": "user", "content": "Return a JSON object with the key ok."}])),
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
    defaults = config()
    init_summary = library_summary()
    init_docs = [d["source"] for d in init_summary["documents"]]

    with gr.Blocks(title="车削工艺助手 · Craft-RAG", analytics_enabled=False) as ui:
        mast = gr.HTML(_render_masthead(init_summary, defaults.get("USTC_MODEL", "")))
        settings = gr.State({})

        with gr.Tabs(elem_id="workspace-tabs"):
            with gr.Tab("工艺问答"):
                state = gr.State([])
                last_result = gr.State(None)
                with gr.Row(elem_classes="bench-row"):
                    with gr.Column(scale=3, elem_classes="work-card"):
                        with gr.Row():
                            gr.Markdown("## 工艺对话与多轮追问")
                            mode = gr.Dropdown(
                                choices=MODE_CHOICES,
                                value="rerank",
                                label="检索策略",
                                scale=1,
                                min_width=190,
                            )
                            clear = gr.Button("新会话", size="sm", scale=0, min_width=76)
                        chat = gr.Chatbot(
                            show_label=False,
                            height=330,
                            buttons=["copy"],
                            placeholder="输入机械加工工艺问题，或点击下方示例快速体验多文档检索、表格参数核对与拒答防线。",
                        )
                        q = gr.Textbox(
                            label="问题或追问",
                            placeholder="例如：论文中的传动轴，粗车和精车分别用哪台机床？（接着可追问：那精车车床的规格是多少？）",
                            max_lines=4,
                        )
                        notice = gr.HTML(elem_id="query-notice")
                        with gr.Row():
                            submit = gr.Button("查询工艺依据", variant="primary", scale=2)
                            export_btn = gr.Button("导出本次问答单 (.md)", scale=1)
                        exported_file = gr.File(label="导出的溯源问答单", interactive=False, visible=True)
                        gr.Examples(
                            examples=[
                                "论文中的传动轴，粗车和精车分别用哪台机床？",
                                "B196C中，HB180～280的碳钢或合金钢，负角外圆刀片、一般精加工、MC6015配FP断屑槽时，每转进给推荐范围是多少？",
                                "只有 MC6025 这个牌号，能否据此唯一确定每转进给量？",
                                "如果只提供O0071这个程序号，能否唯一定位Haas手册中的加工案例？",
                                "请给出车间昨天的实际产量和订单数量",
                            ],
                            inputs=q,
                            label="典型验证示例（含参数表、缺条件追问、歧义定位、超纲拒答）",
                        )
                    with gr.Column(scale=2, elem_classes="work-card"):
                        gr.Markdown("## 引用原文与溯源核查")
                        evidence = gr.HTML(EMPTY_EVIDENCE, elem_id="evidence")
                        with gr.Accordion("检索与推理过程（改写 · 召回/重排分数 · 耗时）", open=False):
                            trace_html = gr.HTML(EMPTY_TRACE)
                        with gr.Accordion("结构化 JSON 输出", open=False):
                            details = gr.JSON(label="结构化结果")

                outputs = [q, state, chat, evidence, trace_html, last_result, notice]
                gr.on(
                    triggers=[q.submit, submit.click],
                    fn=respond,
                    inputs=[q, mode, state, chat, settings],
                    outputs=outputs,
                    api_name="ask",
                    show_progress="minimal",
                ).then(lambda r: r, inputs=[last_result], outputs=[details], api_name=False)
                clear.click(
                    lambda: ("", [], [], EMPTY_EVIDENCE, EMPTY_TRACE, None, "", None),
                    outputs=[q, state, chat, evidence, trace_html, last_result, notice, details],
                    api_name=False,
                )
                export_btn.click(export_qa, inputs=[last_result], outputs=[exported_file], api_name=False)

            with gr.Tab("知识库管理"):
                with gr.Row(elem_classes="bench-row"):
                    with gr.Column(scale=3, elem_classes="work-card"):
                        with gr.Row():
                            gr.Markdown("## 当前知识库概览")
                            kb_refresh = gr.Button("刷新统计", size="sm", scale=0, min_width=90)
                        kb_panel = gr.HTML(_render_kb_panel(init_summary))
                        gr.Markdown("### 移除文档（保留其余文档已有向量，零额外嵌入开销）")
                        with gr.Row():
                            remove_dropdown = gr.Dropdown(
                                choices=init_docs,
                                value=init_docs[0] if init_docs else None,
                                label="选择已入库文档",
                                scale=2,
                            )
                            remove_btn = gr.Button("移除选中文档", scale=1)
                    with gr.Column(scale=2, elem_classes="work-card"):
                        gr.Markdown("## 上传新工艺 PDF 与增量入库")
                        pdf_upload = gr.File(label="选择文本型工艺 PDF", file_types=[".pdf"])
                        page_spec = gr.Textbox(
                            label="页码范围（选填）",
                            placeholder="留空解析整本；或填如 19、1-5,19",
                        )
                        bm25_only_chk = gr.Checkbox(
                            label="仅更新 BM25 稀疏索引（无需向量 API，适合离线快速演示）",
                            value=False,
                        )
                        with gr.Row():
                            preview_btn = gr.Button("解析预览（不写库）")
                            ingest_btn = gr.Button("增量解析并入库", variant="primary")
                        kb_notice = gr.HTML()
                        kb_preview = gr.HTML(EMPTY_PREVIEW)

                kb_refresh.click(refresh_kb, outputs=[mast, kb_panel, remove_dropdown], api_name=False)
                preview_btn.click(handle_preview_pdf, [pdf_upload, page_spec], [kb_notice, kb_preview], api_name=False)
                ingest_btn.click(
                    handle_ingest_pdf,
                    [pdf_upload, page_spec, bm25_only_chk, settings],
                    [kb_notice, mast, kb_panel, remove_dropdown],
                    api_name=False,
                )
                remove_btn.click(
                    handle_remove_doc,
                    [remove_dropdown],
                    [kb_notice, mast, kb_panel, remove_dropdown],
                    api_name=False,
                )

            with gr.Tab("外圆 NC 工单"):
                with gr.Row(elem_classes="bench-row"):
                    with gr.Column(scale=2, elem_classes="work-card"):
                        gr.Markdown("## 零件轮廓与多工况工单配置")
                        preset_job = gr.Dropdown(
                            choices=list(JOB_PRESETS.keys()),
                            value=list(JOB_PRESETS.keys())[0],
                            label="一键加载工况与样件模板（支持负角/正角、多材料、多刀粗精车）",
                        )
                        sample_radio = gr.Radio(
                            choices=SAMPLE_CHOICES,
                            value="两阶外圆.dxf",
                            label="选择测试样件或自定义上传",
                        )
                        drawing = gr.File(label="上传毫米 DXF（选择“自定义上传”时生效）", file_types=[".dxf"])
                        nc_mode = gr.Dropdown(
                            choices=[("混合+重排检索参数行（推荐）", "rerank"), ("BM25 离线检索参数行", "bm25")],
                            value="rerank",
                            label="工艺参数检索模式",
                        )
                        setup = gr.Textbox(
                            label="工单配置 · JSON（支持 multi_pass 与 finish_allowance_mm）",
                            lines=9,
                            value=(EXAMPLES / "教学工单.json").read_text(encoding="utf-8"),
                        )
                        button = gr.Button("校验参数并生成 NC", variant="primary")
                        gr.Markdown(
                            "**教学工位约定**：Haas 两轴外圆车削，毫米直径编程，G54 端面零点，T0101。"
                            "支持从三菱 B196C 负角/7°正角参数表动态匹配材料、硬度、牌号与断屑槽，内置分层粗精车与防穿料回放校验。"
                        )
                    with gr.Column(scale=3, elem_classes="work-card"):
                        gr.Markdown("## 二维刀路回放与生成文件")
                        svg_view = gr.HTML(EMPTY_SVG)
                        nc_evidence = gr.HTML()
                        nc_code_view = gr.HTML()
                        with gr.Row():
                            code = gr.File(label="下载数控程序 · O0701.nc", interactive=False)
                            card = gr.File(label="下载工序卡与原文依据 · JSON", interactive=False)
                preset_job.change(
                    lambda k: (
                        JOB_PRESETS[k][0],
                        (EXAMPLES / JOB_PRESETS[k][1]).read_text(encoding="utf-8"),
                    ),
                    inputs=[preset_job],
                    outputs=[sample_radio, setup],
                    api_name=False,
                )
                button.click(
                    generate,
                    [sample_radio, drawing, setup, nc_mode, settings],
                    [svg_view, nc_evidence, nc_code_view, code, card],
                    api_name="generate",
                )

            with gr.Tab("模型设置"):
                gr.Markdown(
                    "## 模型与 API 设置\n配置仅用于当前网页会话，刷新后恢复本机 `.env` 默认值。"
                    "若本机硅基流动 Key 返回 401，可在此直接填入新 Key 测试并生效，无需重启网页。"
                )
                with gr.Row(elem_classes="bench-row"):
                    with gr.Column(elem_classes="work-card"):
                        gr.Markdown("## 生成服务（LLM）")
                        base = gr.Textbox(label="API 基础地址", value=defaults.get("USTC_API_BASE"))
                        model = gr.Textbox(label="生成模型", value=defaults.get("USTC_MODEL"))
                        key = gr.Textbox(label="生成 API Key（留空沿用同地址已有密钥）", type="password")
                        with gr.Row():
                            preset_ustc_qwen = gr.Button("中科大 qwen3.8-flash-next", size="sm")
                            preset_ustc_glm = gr.Button("中科大 glm-5.3-flash", size="sm")
                            preset_sf = gr.Button("硅基流动 Qwen2.5-7B", size="sm")
                    with gr.Column(elem_classes="work-card"):
                        gr.Markdown("## 检索与重排服务")
                        search_base = gr.Textbox(
                            label="向量与重排序 API 基础地址", value=defaults.get("SILICONFLOW_API_BASE")
                        )
                        gr.Textbox(
                            label="向量模型 · 与现有索引一致（只读）",
                            value=defaults.get("EMBED_MODEL"),
                            interactive=False,
                        )
                        ranker = gr.Textbox(label="重排序模型", value=defaults.get("RERANK_MODEL"))
                        search_key = gr.Textbox(label="检索 API Key（留空沿用同地址已有密钥）", type="password")
                fields = [settings, base, model, key, search_base, ranker, search_key]
                with gr.Row():
                    test = gr.Button("测试当前填写的接口")
                    apply = gr.Button("应用到本会话", variant="primary")
                status = gr.Textbox(label="设置与检测结果", interactive=False, lines=3)

                ustc_default_base = "https://api.llm.ustc.edu.cn/v1"
                preset_ustc_qwen.click(
                    lambda: (ustc_default_base, "qwen3.8-flash-next", "", "已填入中科大 qwen3.8-flash-next，点击「应用到本会话」生效。"),
                    outputs=[base, model, key, status],
                    api_name=False,
                )
                preset_ustc_glm.click(
                    lambda: (ustc_default_base, "glm-5.3-flash", "", "已填入中科大 glm-5.3-flash，点击「应用到本会话」生效。"),
                    outputs=[base, model, key, status],
                    api_name=False,
                )
                preset_sf.click(
                    lambda: (
                        defaults.get("SILICONFLOW_API_BASE", "https://api.siliconflow.cn/v1"),
                        "Qwen/Qwen2.5-7B-Instruct",
                        "",
                        "已填入硅基流动备用模型，点击「应用到本会话」生效。",
                    ),
                    outputs=[base, model, key, status],
                    api_name=False,
                )
                apply.click(apply_settings, fields, [settings, key, search_key, status], api_name=False)
                test.click(check_services, fields, status, api_name=False)
    return ui


def launch(port=None):
    theme = gr.themes.Soft(primary_hue="teal", neutral_hue="slate", font=["system-ui", "sans-serif"]).set(
        body_background_fill="#eff3f2",
        block_background_fill="white",
        border_color_primary="#d5dfdc",
        button_primary_background_fill="#17675e",
        button_primary_background_fill_hover="#10564e",
        button_primary_text_color="white",
    )
    create_app().launch(
        server_name="127.0.0.1",
        server_port=port,
        allowed_paths=[str(PDFS)],
        share=False,
        theme=theme,
        css_paths=[ASSETS / "workbench.css"],
        footer_links=[],
    )


if __name__ == "__main__":
    launch()
