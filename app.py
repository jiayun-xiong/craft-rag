"""Enterprise minimalist Gradio workbench for machining RAG Q&A, KB management, NC output, and settings."""
import html
import json
import os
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

EMPTY_EVIDENCE = '<p class="evidence-empty">提交工艺问题后，系统将在此展示逐条绑定的手册原页与结构化参数依据。</p>'
EMPTY_TRACE = '<p class="evidence-empty">暂无检索记录。提问后可在此核查多轮改写、双路名次与重排耗时。</p>'
EMPTY_PREVIEW = '<p class="evidence-empty">上传文本型 PDF 后点击「解析预览」，可先核对正文与表格抽取效果再入库。</p>'
EMPTY_SVG = '<p class="evidence-empty">选择内置样件或上传毫米级 DXF，点击「校验参数并生成 NC」即可实时渲染二维刀路仿真。</p>'

MODE_CHOICES = [
    ("混合召回 + 重排序", "rerank"),
    ("稠密 + BM25（RRF）", "hybrid"),
    ("仅稠密向量", "dense"),
    ("仅关键词（BM25）", "bm25"),
]

SAMPLE_CHOICES = [
    ("两阶外圆 · 单道精车", "两阶外圆.dxf"),
    ("三阶外圆 · 多阶精车", "三阶外圆.dxf"),
    ("深余量阶梯轴 · 多刀粗精", "深余量多刀阶梯轴.dxf"),
    ("圆弧轮廓 · 安全拦截测试", "圆弧轮廓_拦截样例.dxf"),
    ("自定义上传 DXF", "__upload__"),
]

JOB_PRESETS = {
    "S45C 负角 MC6015 FP · 单道精车": ("两阶外圆.dxf", "教学工单.json"),
    "S45C 负角 MC6025 FP · 多刀粗精": ("深余量多刀阶梯轴.dxf", "多刀工单_MC6025.json"),
    "SS400 7°正角 MC6015 FP · 精车": ("两阶外圆.dxf", "软钢正角工单_SS400.json"),
}

QUICK_PROMPTS = [
    ("S45C 精车进给", "B196C中，HB180～280的碳钢或合金钢，负角外圆刀片、一般精加工、MC6015配FP断屑槽时，每转进给推荐范围是多少？"),
    ("传动轴设备分配", "论文中的传动轴，粗车和半精车、精车分别分配到哪台机床？"),
    ("MC6025 缺条件", "只有MC6025这个牌号，能否据此唯一确定每转进给量？"),
    ("G41 刀补方向", "Haas 2025铣床手册中，G41刀具半径补偿表示左侧还是右侧补偿？"),
]


def _pretty_json_file(path: Path) -> str:
    return json.dumps(json.loads(path.read_text(encoding="utf-8")), ensure_ascii=False, indent=2)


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


def _section_head(title, desc="", border=True):
    cls = "section-head" if border else "section-head no-border"
    sub = f'<span class="section-desc">{html.escape(desc)}</span>' if desc else ""
    return f'<div class="{cls}"><h2 class="section-title">{html.escape(title)}</h2>{sub}</div>'


def _format_evidence_body(text: str, is_table: bool) -> str:
    """Format pipe-delimited table rows as a clean 2-column key-value grid; keep prose clean."""
    if not is_table or " | " not in text:
        return f"<pre>{html.escape(text)}</pre>"
    lines = text.splitlines()
    title = lines[0].strip() if len(lines) > 1 else ""
    body = " | ".join(lines[1:]) if len(lines) > 1 else lines[0]
    grouped = {}
    for seg in body.split(" | "):
        if ":" in seg:
            k, v = seg.split(":", 1)
            k, v = k.strip(), v.strip()
            if k in grouped and v not in grouped[k]:
                grouped[k] = f"{grouped[k]} · {v}"
            elif k not in grouped:
                grouped[k] = v
    if not grouped:
        return f"<pre>{html.escape(text)}</pre>"
    items = "".join(
        f'<div class="kv-item"><span class="kv-k">{html.escape(k)}</span>'
        f'<span class="kv-v">{html.escape(v)}</span></div>'
        for k, v in grouped.items()
    )
    head = f'<div class="kv-title">{html.escape(title)}</div>' if title else ""
    return f'<div class="kv-card">{head}<div class="kv-grid">{items}</div></div>'


def _render_topbar(summary, model_name):
    dot_cls = "status-dot" if summary["has_dense"] else "status-dot warn"
    idx_label = "双索引就绪" if summary["has_dense"] else "BM25 离线模式"
    return f"""<header class="topbar">
      <div class="topbar-left">
        <div class="brand-mark">CR</div>
        <div class="topbar-title-wrap">
          <h1 class="topbar-title">CraftRAG 工艺智库</h1>
          <p class="topbar-sub">企业级机械加工工艺检索、参数核查与数控编程工作台</p>
        </div>
      </div>
      <div class="topbar-meta">
        <span class="meta-pill"><span class="{dot_cls}"></span>{idx_label}</span>
        <span class="meta-pill">{len(summary['documents'])} 份规程 · {summary['total_pages']} 页 · {summary['total_chunks']} 条目</span>
        <span class="meta-pill">模型 {html.escape(model_name or '未配置')}</span>
      </div>
    </header>"""


def _render_kb_kpis(summary):
    idx_mode = "Chroma + BM25" if summary["has_dense"] else "仅 BM25"
    return f"""<div class="kpi-grid">
      <div class="kpi-box"><div class="kpi-label">已入库工艺规程</div><div class="kpi-value">{len(summary['documents'])}</div><div class="kpi-sub">快照 {html.escape(summary['snapshot'] or '未建库')}</div></div>
      <div class="kpi-box"><div class="kpi-label">覆盖原文档页数</div><div class="kpi-value">{summary['total_pages']}</div><div class="kpi-sub">页码级精准定位</div></div>
      <div class="kpi-box"><div class="kpi-label">正文语义切片</div><div class="kpi-value">{summary['text_chunks']}</div><div class="kpi-sub">500 字滑窗 / 75 字重叠</div></div>
      <div class="kpi-box"><div class="kpi-label">结构化参数表格行</div><div class="kpi-value">{summary['table_rows']}</div><div class="kpi-sub">{idx_mode}</div></div>
    </div>"""


def _render_kb_table(summary):
    if not summary["documents"]:
        return '<p class="evidence-empty">当前知识库为空，请在右侧上传工艺 PDF 执行入库。</p>'
    rows = []
    for doc in summary["documents"]:
        rows.append(
            f"<tr><td class='nowrap'><strong>{html.escape(doc['source'])}</strong></td>"
            f"<td>{doc['page_count']} 页（{html.escape(_format_pages(doc['pages']))}）</td>"
            f"<td class='num'>{doc['text_chunks']}</td>"
            f"<td class='num'>{doc['table_rows']}</td>"
            f"<td class='num'><strong>{doc['total_chunks']}</strong></td></tr>"
        )
    return (
        '<div class="table-wrap"><div class="table-scroll"><table class="data-table"><thead><tr>'
        "<th>规程文档</th><th>覆盖页码</th><th class='num'>正文切片</th><th class='num'>表格行</th><th class='num'>合计</th>"
        "</tr></thead><tbody>" + "".join(rows) + "</tbody></table></div></div>"
    )


def _render_trace(result):
    trace = result.get("trace") or {}
    sec = result.get("seconds") or {}
    mode_name = dict((v, k) for k, v in MODE_CHOICES).get(trace.get("mode"), trace.get("mode", ""))
    chips = [
        f'<span class="trace-chip">策略：{html.escape(str(mode_name))}</span>',
        f'<span class="trace-chip">总耗时 {sec.get("total", 0):.2f}s</span>',
        f'<span class="trace-chip">改写 {sec.get("rewrite", 0):.2f}s · 检索 {sec.get("retrieve", 0):.2f}s · 生成 {sec.get("generate", 0):.2f}s</span>',
        f'<span class="trace-chip">路径：{html.escape(str(result.get("method", "llm")))}</span>',
    ]
    if trace.get("gated_out"):
        chips.append(
            f'<span class="trace-chip warn">低分早退拦截（最高 {trace.get("top_score")} &lt; {trace.get("threshold")}）</span>'
        )
    rewritten_html = ""
    if result.get("standalone") and result.get("standalone") != result.get("question"):
        rewritten_html = (
            f'<div class="info-notice" style="margin-bottom:10px">'
            f'<strong>多轮独立问句：</strong>{html.escape(result["standalone"])}</div>'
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
            rrf_part = f" ({c['rrf_score']:.3f})" if c.get("rrf_score") is not None else ""
            if c.get("rerank_score") is not None:
                primary = f"{c['rerank_score']:.4f}"
            elif c.get("score") is not None:
                primary = f"BM25 {c['score']:.1f}"
            elif c.get("distance") is not None:
                primary = f"d={c['distance']:.3f}"
            else:
                primary = "—"
            stem = Path(c["source"]).stem
            short_stem = stem if len(stem) <= 16 else stem[:14] + "…"
            sub_loc = f"p.{c['page']}" + (f" · r{c['row']}" if c.get("row") else "")
            rows.append(
                f"<tr><td class='nowrap'>[{c['ref']}]</td>"
                f"<td><div class='trace-loc-main' title='{html.escape(c['source'])}'>{html.escape(short_stem)}</div>"
                f"<div class='trace-loc-sub'>{html.escape(sub_loc)}</div></td>"
                f"<td class='num'>{bm_r} / {dn_r}</td>"
                f"<td class='num'><strong>{primary}</strong><span style='color:#6b7280;font-size:11px'>{rrf_part}</span></td></tr>"
            )
        table = (
            '<div class="table-wrap"><div class="table-scroll"><table class="data-table compact"><thead><tr>'
            "<th>#</th><th>来源与页码</th><th class='num'>召回</th><th class='num'>精排 (RRF)</th>"
            "</tr></thead><tbody>" + "".join(rows) + "</tbody></table></div></div>"
        )
    return '<div class="trace-meta">' + "".join(chips) + "</div>" + rewritten_html + table


def question_error(message):
    notice = f'<div role="alert" class="query-notice">{html.escape(message)}</div>'
    return gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip(), notice


def respond(question, mode, history, messages, settings=None):
    if not question or not question.strip() or len(question.strip()) > 2000:
        return question_error("请输入 1～2000 字的工艺问题。")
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
        is_tbl = bool(ref.get("row"))
        loc_tag = (
            f'<span class="loc-badge">表 {html.escape(str(ref["table"]))} · 第 {ref["row"]} 行</span>'
            if is_tbl
            else '<span class="loc-badge">正文切片</span>'
        )
        pdf_path = PDFS / name
        link = (
            f'<a href="/gradio_api/file={quote(str(pdf_path))}#page={page}" target="_blank">打开原 PDF 第 {page} 页 ↗</a>'
            if pdf_path.is_file()
            else '<span style="font-size:12px;color:#6b7280">（本地未附同名 PDF 原件）</span>'
        )
        body_html = _format_evidence_body(ref["text"], is_tbl)
        sources.append(
            f'<details open><summary><span class="ref-badge">[{key}]</span>'
            f'<span>{html.escape(name)} · 第 {page} 页</span>{loc_tag}</summary>'
            f"{link}{body_html}</details>"
        )
    turns = (history + [{"问题": result["standalone"], "答案": text}])[-3:]
    messages = list(messages or []) + [{"role": "user", "content": question}, {"role": "assistant", "content": text}]
    ev_html = "".join(sources) or '<p class="evidence-empty">本次回复未引用具体手册条目（已触发缺口提示或安全拒答）。</p>'
    return "", turns, messages, ev_html, _render_trace(result), result, ""


def export_qa(last_result):
    if not last_result:
        raise gr.Error("当前没有可导出的问答记录，请先提交一次查询。")
    out_dir = ROOT / "output/exports"
    out_dir.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=out_dir, prefix="craft-qa-", suffix=".md", encoding="utf-8", delete=False) as f:
        f.write(answer_markdown(last_result))
        return gr.update(value=f.name, visible=True)


def refresh_kb():
    summary = library_summary()
    choices = [d["source"] for d in summary["documents"]]
    return (
        _render_topbar(summary, config().get("USTC_MODEL", "")),
        _render_kb_kpis(summary),
        _render_kb_table(summary),
        gr.update(choices=choices, value=choices[0] if choices else None),
    )


def handle_preview_pdf(pdf_file, page_spec):
    if not pdf_file:
        return '<div role="alert" class="query-notice">请先选择一份文本型工艺 PDF 文件。</div>', EMPTY_PREVIEW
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
        f'提取 <strong>{n_text}</strong> 个正文切片、<strong>{n_rows}</strong> 个结构化表格行（尚未写库）。</div>'
        + warn_html
    )
    sample_cards = []
    for idx, c in enumerate(chunks[:6], 1):
        is_tbl = c["kind"] == "table_row"
        tag = "表格行" if is_tbl else "正文"
        body = _format_evidence_body(c["text"][:320], is_tbl)
        sample_cards.append(
            f'<details{" open" if idx == 1 else ""}><summary><span class="ref-badge">#{idx}</span>'
            f'<span>第 {c["page"]} 页 · {html.escape(c["section"])}</span>'
            f'<span class="loc-badge">{tag}</span></summary>{body}</details>'
        )
    if len(chunks) > 6:
        sample_cards.append(f'<p style="font-size:12px;color:#6b7280;margin:4px 0 0">仅预览前 6 条，共 {len(chunks)} 条待入库。</p>')
    return notice, '<div id="evidence">' + ("".join(sample_cards) or EMPTY_PREVIEW) + "</div>"


def handle_ingest_pdf(pdf_file, page_spec, bm25_only, settings=None):
    if not pdf_file:
        notice = '<div role="alert" class="query-notice">请先选择一份文本型工艺 PDF 文件。</div>'
        return notice, gr.skip(), gr.skip(), gr.skip(), gr.skip()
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
        return f'<div role="alert" class="query-notice">入库失败：{html.escape(msg)}</div>', gr.skip(), gr.skip(), gr.skip(), gr.skip()
    mode_desc = "BM25 稀疏索引" if bm25_only else "Chroma + BM25 双索引"
    notice = (
        f'<div class="info-notice">增量入库成功（{mode_desc}）：新增 <strong>{info["added_pages"]}</strong> 页 / '
        f'<strong>{info["added_chunks"]}</strong> 条目，当前总条目 <strong>{info["total_chunks"]}</strong>'
        f'（快照 {html.escape(info["snapshot"])}）。</div>'
    )
    topbar, kpis, table, dropdown = refresh_kb()
    return notice, topbar, kpis, table, dropdown


def handle_remove_doc(source_name):
    if not source_name:
        return '<div role="alert" class="query-notice">请选择要移除的文档。</div>', gr.skip(), gr.skip(), gr.skip(), gr.skip()
    try:
        info = remove_source(source_name)
    except Exception as exc:
        return f'<div role="alert" class="query-notice">{html.escape(str(exc))}</div>', gr.skip(), gr.skip(), gr.skip(), gr.skip()
    notice = (
        f'<div class="info-notice">已移除 <strong>{html.escape(source_name)}</strong>（减少 {info["removed_chunks"]} 条，'
        f'剩余 {info["total_chunks"]} 条，复用其余向量零额外嵌入开销）。</div>'
    )
    topbar, kpis, table, dropdown = refresh_kb()
    return notice, topbar, kpis, table, dropdown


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
        f"vc {limits['vc_m_min'][0]}–{limits['vc_m_min'][1]} m/min · "
        f"f {limits['feed_mm_rev'][0]}–{limits['feed_mm_rev'][1]} mm/rev · "
        f"ap {limits['ap_mm'][0]}–{limits['ap_mm'][1]} mm"
        if limits
        else ""
    )
    ev_card = (
        f'<div class="info-notice"><strong>工艺规范核验通过（粗车 {n_rough} 刀 / 精车 {n_fin} 刀）</strong> · '
        f'{html.escape(card_data["source"])} p.{card_data["page"]} · {html.escape(str(card_data["table"]))} 行 {card_data["row"]}'
        f'<div style="margin-top:4px;font-family:ui-monospace,monospace;font-size:12px">{html.escape(lim_txt)}</div></div>'
    )
    return (
        svg_html,
        ev_card,
        gr.update(value=nc_text, visible=True),
        gr.update(value=str(path / "O0701.nc"), visible=True),
        gr.update(value=str(path / "工序卡.json"), visible=True),
    )


def apply_settings(previous, *fields):
    try:
        values = select_settings(config(), previous, *fields)
    except ValueError as exc:
        raise gr.Error(str(exc)) from None
    summary = library_summary()
    return (
        values,
        "",
        "",
        f"配置已生效（当前会话）。生成模型：{values['USTC_MODEL']}；重排序模型：{values['RERANK_MODEL']}。",
        _render_topbar(summary, values["USTC_MODEL"]),
    )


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
            ("生成模型", lambda: model_chat([{"role": "user", "content": "Return a JSON object with the key ok."}])),
        ]
        for label, check in checks:
            try:
                if not check():
                    raise ValueError("empty response")
                results.append(f"✓ {label}：连接正常")
            except Exception as exc:
                results.append(f"✕ {label}：{explain(exc)}")
    return "\n".join(results)


def create_app():
    defaults = config()
    init_summary = library_summary()
    init_docs = [d["source"] for d in init_summary["documents"]]

    with gr.Blocks(title="CraftRAG · 企业级工艺智库", analytics_enabled=False) as ui:
        topbar = gr.HTML(_render_topbar(init_summary, defaults.get("USTC_MODEL", "")))
        settings = gr.State({})

        with gr.Tabs(elem_id="workspace-tabs"):
            # ==================== TAB 1: 工艺问答 ====================
            with gr.Tab("工艺问答"):
                state = gr.State([])
                last_result = gr.State(None)
                with gr.Row(elem_classes="bench-row"):
                    with gr.Column(scale=3, elem_classes="work-card"):
                        gr.HTML(_section_head("工艺检索与多轮问答", "严格依据已入库工艺规程作答，缺依据自动拒答"))
                        with gr.Row(elem_classes="qa-toolbar"):
                            mode = gr.Dropdown(
                                choices=MODE_CHOICES,
                                value="rerank",
                                label="检索策略",
                                scale=3,
                                min_width=180,
                            )
                            export_btn = gr.Button("导出报告", scale=0, min_width=94)
                            clear = gr.Button("新会话", scale=0, min_width=80)
                        chat = gr.Chatbot(
                            show_label=False,
                            height=340,
                            buttons=["copy"],
                            elem_classes="chat-stream",
                            placeholder="输入工艺参数、机床选型或编程规范问题；支持连续上下文追问。",
                        )
                        with gr.Row(elem_classes="qa-composer"):
                            q = gr.Textbox(
                                show_label=False,
                                placeholder="输入工艺问题或追问，按 Enter 发送…",
                                lines=1,
                                max_lines=4,
                                scale=5,
                            )
                            submit = gr.Button("发送查询", variant="primary", scale=1, min_width=104)
                        notice = gr.HTML(elem_id="query-notice")
                        exported_file = gr.File(
                            label="已导出的溯源报告 (.md)",
                            interactive=False,
                            visible=False,
                            elem_classes="download-card",
                        )
                        with gr.Row(elem_classes="prompt-bar"):
                            for label, prompt_text in QUICK_PROMPTS:
                                chip = gr.Button(label, size="sm", elem_classes="prompt-chip", scale=0)
                                chip.click(lambda t=prompt_text: t, outputs=[q], api_name=False)

                    with gr.Column(scale=2, elem_classes="work-card"):
                        gr.HTML(_section_head("引用溯源", "每条数值均经原文一致性核验，可直达 PDF 原页"))
                        evidence = gr.HTML(EMPTY_EVIDENCE, elem_id="evidence")
                        with gr.Accordion("检索追踪与耗时", open=False, elem_classes="clean-accordion"):
                            trace_html = gr.HTML(EMPTY_TRACE)
                        with gr.Accordion("结构化工艺 JSON", open=False, elem_classes="clean-accordion"):
                            details = gr.JSON(label="JSON 契约")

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
                    lambda: ("", [], [], EMPTY_EVIDENCE, EMPTY_TRACE, None, "", None, gr.update(value=None, visible=False)),
                    outputs=[q, state, chat, evidence, trace_html, last_result, notice, details, exported_file],
                    api_name=False,
                )
                export_btn.click(export_qa, inputs=[last_result], outputs=[exported_file], api_name=False)

            # ==================== TAB 2: 知识库管理 ====================
            with gr.Tab("知识库管理"):
                kb_kpis = gr.HTML(_render_kb_kpis(init_summary))
                with gr.Row(elem_classes="bench-row"):
                    with gr.Column(scale=3, elem_classes="work-card"):
                        with gr.Row(elem_classes="section-row"):
                            gr.HTML(_section_head("已入库工艺规程", "双索引快照原子发布，支持追溯至原页与表行", border=False))
                            kb_refresh = gr.Button("刷新", size="sm", scale=0, min_width=72)
                        kb_table = gr.HTML(_render_kb_table(init_summary))
                        with gr.Accordion("文档维护与移除（复用其余向量，零额外嵌入开销）", open=False, elem_classes="clean-accordion"):
                            with gr.Row(elem_classes="qa-toolbar"):
                                remove_dropdown = gr.Dropdown(
                                    choices=init_docs,
                                    value=init_docs[0] if init_docs else None,
                                    label="选择需移除的规程文档",
                                    scale=3,
                                )
                                remove_btn = gr.Button("移除文档", scale=1)

                    with gr.Column(scale=2, elem_classes="work-card"):
                        gr.HTML(_section_head("导入工艺文档", "支持文本型 PDF 解析预览与增量建库"))
                        pdf_upload = gr.File(label="工艺规程 PDF", file_types=[".pdf"], elem_classes="upload-dropzone")
                        page_spec = gr.Textbox(
                            label="页码范围（选填）",
                            placeholder="留空解析整本；示例：19 或 1-5,19",
                        )
                        bm25_only_chk = gr.Checkbox(
                            label="仅构建 BM25 稀疏索引（离线快速模式）",
                            value=False,
                        )
                        with gr.Row():
                            preview_btn = gr.Button("解析预览", scale=1)
                            ingest_btn = gr.Button("增量入库", variant="primary", scale=1)
                        kb_notice = gr.HTML()
                        kb_preview = gr.HTML(EMPTY_PREVIEW)

                kb_refresh.click(refresh_kb, outputs=[topbar, kb_kpis, kb_table, remove_dropdown], api_name=False)
                preview_btn.click(handle_preview_pdf, [pdf_upload, page_spec], [kb_notice, kb_preview], api_name=False)
                ingest_btn.click(
                    handle_ingest_pdf,
                    [pdf_upload, page_spec, bm25_only_chk, settings],
                    [kb_notice, topbar, kb_kpis, kb_table, remove_dropdown],
                    api_name=False,
                )
                remove_btn.click(
                    handle_remove_doc,
                    [remove_dropdown],
                    [kb_notice, topbar, kb_kpis, kb_table, remove_dropdown],
                    api_name=False,
                )

            # ==================== TAB 3: 数控工艺与程序 ====================
            with gr.Tab("数控工艺与程序"):
                with gr.Row(elem_classes="bench-row"):
                    with gr.Column(scale=2, elem_classes="work-card"):
                        gr.HTML(_section_head("轮廓图纸与工况参数", "动态核对原厂切削表并规划分层走刀"))
                        preset_job = gr.Dropdown(
                            choices=list(JOB_PRESETS.keys()),
                            value=list(JOB_PRESETS.keys())[0],
                            label="工况预设模板",
                        )
                        sample_select = gr.Dropdown(
                            choices=SAMPLE_CHOICES,
                            value="两阶外圆.dxf",
                            label="零件轮廓样件",
                        )
                        nc_mode = gr.Dropdown(
                            choices=[("混合召回 + 重排序（推荐）", "rerank"), ("BM25 离线检索", "bm25")],
                            value="rerank",
                            label="工艺参数检索模式",
                        )
                        with gr.Accordion("上传自定义毫米 DXF（选择“自定义上传”时生效）", open=False, elem_classes="clean-accordion"):
                            drawing = gr.File(label="TURN_PROFILE 开放轮廓 DXF", file_types=[".dxf"], elem_classes="upload-dropzone")
                        setup = gr.Textbox(
                            label="工单配置（JSON）",
                            lines=9,
                            elem_classes="json-editor",
                            value=_pretty_json_file(EXAMPLES / "教学工单.json"),
                        )
                        button = gr.Button("校验参数并生成 NC", variant="primary")
                        gr.HTML(
                            '<p style="font-size:12px;color:#6b7280;margin:2px 0 0;line-height:1.55">'
                            "适用边界：Haas 两轴毫米外圆车削（G54 端面零点 · T0101 · 直径编程），"
                            "内置防穿料、防超切深与卡爪安全界校验；上机前须经目标控制器复核。</p>"
                        )

                    with gr.Column(scale=3, elem_classes="work-card"):
                        gr.HTML(_section_head("二维刀路仿真与程序交付", "粗车 / 精车 / 快移轨迹与原厂依据"))
                        svg_view = gr.HTML(EMPTY_SVG)
                        nc_evidence = gr.HTML()
                        nc_code_view = gr.Code(
                            label="数控程序预览（O0701.nc · 可直接复制）",
                            language=None,
                            interactive=False,
                            visible=False,
                            lines=14,
                            elem_classes="code-surface",
                        )
                        with gr.Row():
                            code = gr.File(label="下载数控程序（O0701.nc）", interactive=False, visible=False, elem_classes="download-card")
                            card = gr.File(label="下载结构化工序卡（JSON）", interactive=False, visible=False, elem_classes="download-card")

                preset_job.change(
                    lambda k: (
                        JOB_PRESETS[k][0],
                        _pretty_json_file(EXAMPLES / JOB_PRESETS[k][1]),
                    ),
                    inputs=[preset_job],
                    outputs=[sample_select, setup],
                    api_name=False,
                )
                button.click(
                    generate,
                    [sample_select, drawing, setup, nc_mode, settings],
                    [svg_view, nc_evidence, nc_code_view, code, card],
                    api_name="generate",
                )

            # ==================== TAB 4: 系统配置 ====================
            with gr.Tab("系统配置"):
                with gr.Row(elem_classes="bench-row equal-row"):
                    with gr.Column(elem_classes="work-card"):
                        gr.HTML(_section_head("生成模型服务（LLM）", "兼容 OpenAI Chat Completions 与 JSON 模式"))
                        base = gr.Textbox(label="API 基础地址", value=defaults.get("USTC_API_BASE"))
                        model = gr.Textbox(label="模型名称", value=defaults.get("USTC_MODEL"))
                        key = gr.Textbox(
                            label="API Key",
                            type="password",
                            placeholder="留空沿用同地址已存密钥",
                        )
                        with gr.Row(elem_classes="prompt-bar"):
                            preset_ustc_qwen = gr.Button("qwen3.8-flash-next", size="sm", elem_classes="prompt-chip", scale=0)
                            preset_ustc_glm = gr.Button("glm-5.3-flash", size="sm", elem_classes="prompt-chip", scale=0)
                            preset_sf = gr.Button("Qwen2.5-7B", size="sm", elem_classes="prompt-chip", scale=0)

                    with gr.Column(elem_classes="work-card"):
                        gr.HTML(_section_head("检索与重排服务", "Embedding 模型须与当前索引快照保持一致"))
                        search_base = gr.Textbox(
                            label="向量与重排序 API 地址", value=defaults.get("SILICONFLOW_API_BASE")
                        )
                        gr.Textbox(
                            label="向量模型（只读）",
                            value=defaults.get("EMBED_MODEL"),
                            interactive=False,
                        )
                        ranker = gr.Textbox(label="重排序模型", value=defaults.get("RERANK_MODEL"))
                        search_key = gr.Textbox(
                            label="API Key",
                            type="password",
                            placeholder="留空沿用同地址已存密钥",
                        )

                with gr.Column(elem_classes="work-card"):
                    with gr.Row():
                        test = gr.Button("测试接口连通性", scale=1)
                        apply = gr.Button("应用到当前会话", variant="primary", scale=1)
                    status = gr.Textbox(
                        label="连通性检测与配置状态",
                        interactive=False,
                        lines=2,
                        placeholder="点击「测试接口连通性」逐项验证向量、重排与生成服务；修改仅对当前会话有效。",
                    )

                fields = [settings, base, model, key, search_base, ranker, search_key]
                ustc_default_base = "https://api.llm.ustc.edu.cn/v1"
                preset_ustc_qwen.click(
                    lambda: (ustc_default_base, "qwen3.8-flash-next", "", "已填充 qwen3.8-flash-next，点击「应用到当前会话」生效。"),
                    outputs=[base, model, key, status],
                    api_name=False,
                )
                preset_ustc_glm.click(
                    lambda: (ustc_default_base, "glm-5.3-flash", "", "已填充 glm-5.3-flash，点击「应用到当前会话」生效。"),
                    outputs=[base, model, key, status],
                    api_name=False,
                )
                preset_sf.click(
                    lambda: (
                        defaults.get("SILICONFLOW_API_BASE", "https://api.siliconflow.cn/v1"),
                        "Qwen/Qwen2.5-7B-Instruct",
                        "",
                        "已填充硅基流动备用模型，点击「应用到当前会话」生效。",
                    ),
                    outputs=[base, model, key, status],
                    api_name=False,
                )
                apply.click(apply_settings, fields, [settings, key, search_key, status, topbar], api_name=False)
                test.click(check_services, fields, status, api_name=False)
    return ui


def launch(port=None):
    no_proxy = os.environ.get("NO_PROXY") or os.environ.get("no_proxy") or ""
    existing = {h.strip() for h in no_proxy.split(",") if h.strip()}
    existing.update({"127.0.0.1", "localhost"})
    os.environ["NO_PROXY"] = os.environ["no_proxy"] = ",".join(sorted(existing))
    theme = gr.themes.Base(
        primary_hue="neutral",
        neutral_hue="slate",
        font=["-apple-system", "BlinkMacSystemFont", "Inter", "PingFang SC", "sans-serif"],
    ).set(
        body_background_fill="#f5f6f8",
        block_background_fill="#ffffff",
        block_border_color="#e5e7eb",
        block_shadow="none",
        input_background_fill="#ffffff",
        input_border_color="#d1d5db",
        input_border_width="1px",
        button_primary_background_fill="#111827",
        button_primary_background_fill_hover="#1f2937",
        button_primary_text_color="#ffffff",
        button_secondary_background_fill="#ffffff",
        button_secondary_border_color="#d1d5db",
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
