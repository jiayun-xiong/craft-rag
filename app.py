"""Serene enterprise Gradio workbench with light vertical sidebar and live /v1/models discovery."""
import html
import json
import os
import re
import shutil
import time
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import quote

import gradio as gr
import httpx

from ingest import add_pdf, preview_pdf, remove_source
from nc_job import export
from src.generation.pipeline import answer_markdown, answer_text, ask, chat as model_chat
from src.model_settings import explain, fetch_available_models, select_settings, use_settings
from src.nc.turning import Setup
from src.retrieval.chunks import parse_page_spec
from src.retrieval.rerank import rerank
from src.retrieval.store import ROOT, config, library_summary, vectors

PDFS = ROOT / "data/raw_pdfs"
EXAMPLES = ROOT / "examples"
ASSETS = ROOT / "assets"

NAV_TITLES = {
    "qa": "工艺检索与问答",
    "nc": "数控工艺与编程",
    "kb": "工艺知识库",
    "cfg": "系统与模型配置",
}

ICO_CHAT = (
    '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" '
    'stroke-linecap="round" stroke-linejoin="round"><path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/>'
    '<path d="M8 9h8"/><path d="M8 13h5"/></svg>'
)
ICO_SHIELD = (
    '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" '
    'stroke-linecap="round" stroke-linejoin="round"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>'
    '<path d="m9 12 2 2 4-4"/></svg>'
)
ICO_DB = (
    '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" '
    'stroke-linecap="round" stroke-linejoin="round"><ellipse cx="12" cy="5" rx="9" ry="3"/>'
    '<path d="M3 5v14c0 1.66 4 3 9 3s9-1.34 9-3V5"/><path d="M3 12c0 1.66 4 3 9 3s9-1.34 9-3"/></svg>'
)
ICO_UPLOAD = (
    '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" '
    'stroke-linecap="round" stroke-linejoin="round"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/>'
    '<polyline points="17 8 12 3 7 8"/><line x1="12" y1="3" x2="12" y2="15"/></svg>'
)
ICO_CNC = (
    '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" '
    'stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="8"/><circle cx="12" cy="12" r="2"/>'
    '<line x1="22" y1="12" x2="18" y2="12"/><line x1="6" y1="12" x2="2" y2="12"/>'
    '<line x1="12" y1="6" x2="12" y2="2"/><line x1="12" y1="22" x2="12" y2="18"/></svg>'
)
ICO_VIEWPORT = (
    '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" '
    'stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="3" width="18" height="18" rx="2"/>'
    '<path d="M3 9h18"/><path d="M9 21V9"/></svg>'
)
ICO_CPU = (
    '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" '
    'stroke-linecap="round" stroke-linejoin="round"><rect x="4" y="4" width="16" height="16" rx="2"/>'
    '<rect x="9" y="9" width="6" height="6"/><line x1="9" y1="1" x2="9" y2="4"/><line x1="15" y1="1" x2="15" y2="4"/>'
    '<line x1="9" y1="20" x2="9" y2="23"/><line x1="15" y1="20" x2="15" y2="23"/><line x1="20" y1="9" x2="23" y2="9"/>'
    '<line x1="20" y1="14" x2="23" y2="14"/><line x1="1" y1="9" x2="4" y2="9"/><line x1="1" y1="14" x2="4" y2="14"/></svg>'
)
ICO_PULSE = (
    '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" '
    'stroke-linecap="round" stroke-linejoin="round"><polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/></svg>'
)
ICO_CHECK = (
    '<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" '
    'stroke-linecap="round" stroke-linejoin="round"><polyline points="20 6 9 17 4 12"/></svg>'
)

EMPTY_EVIDENCE = f"""<div class="protocol-card">
  <div class="protocol-item">
    <div class="protocol-dot">{ICO_CHECK}</div>
    <span class="protocol-title">页码与表行强制溯源</span>
    <span class="protocol-desc">直达 PDF 原页</span>
  </div>
  <div class="protocol-item">
    <div class="protocol-dot">{ICO_CHECK}</div>
    <span class="protocol-title">双路召回与交叉重排</span>
    <span class="protocol-desc">BM25 + BGE-M3</span>
  </div>
  <div class="protocol-item">
    <div class="protocol-dot">{ICO_CHECK}</div>
    <span class="protocol-title">缺依据自动安全拒答</span>
    <span class="protocol-desc">低分早退防线</span>
  </div>
</div>"""

EMPTY_TRACE = '<p class="evidence-empty">提问后展示分段耗时比例与候选精排置信度。</p>'
EMPTY_PREVIEW = '<p class="evidence-empty">上传文本型 PDF 后点击「解析预览」核对抽取结果。</p>'
EMPTY_SVG = '<p class="evidence-empty">选择左侧工况模板或上传 DXF，点击「校验参数并生成 NC」渲染二维刀路。</p>'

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
    ("传动轴机床分配", "论文中的传动轴，粗车和半精车、精车分别分配到哪台机床？"),
    ("MC6025 缺条件核验", "只有MC6025这个牌号，能否据此唯一确定每转进给量？"),
    ("G41 刀补方向", "Haas 2025铣床手册中，G41刀具半径补偿表示左侧还是右侧补偿？"),
]

_NUM_SPEC_RE = re.compile(r"^\s*[\d<>≤≥~～—\-.,/]+(\s*(mm|m/min|mm/rev|HB|rpm|°|%))?[\s\d~～—\-.,/()]*$", re.I)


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


def _panel_hd(title, icon_svg=ICO_CHAT, tone=""):
    ico_cls = f"panel-ico {tone}".strip()
    return (
        f'<div class="panel-hd"><div class="panel-hd-left">'
        f'<div class="{ico_cls}">{icon_svg}</div>'
        f'<h2 class="panel-title">{html.escape(title)}</h2>'
        f'</div></div>'
    )


def _render_sidebar_brand():
    return """<div class="sb-brand">
      <div class="sb-logo">
        <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="white" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
          <polygon points="12 2 21 7 21 17 12 22 3 17 3 7 12 2"/>
          <circle cx="12" cy="12" r="3"/>
          <line x1="12" y1="2" x2="12" y2="9"/>
        </svg>
      </div>
      <div class="sb-brand-text">
        <span class="sb-wordmark">CraftRAG</span>
        <span class="sb-tagline">企业工艺智库</span>
      </div>
    </div>"""


def _render_sidebar_telemetry(summary, model_name):
    total = max(1, summary["total_chunks"])
    tbl_pct = round(summary["table_rows"] / total * 100, 1)
    txt_pct = round(100.0 - tbl_pct, 1)
    beacon_cls = "beacon" if summary["has_dense"] else "beacon warn"
    idx_txt = "双索引在线" if summary["has_dense"] else "BM25 离线"
    return f"""<div class="sb-telemetry">
      <div class="sb-tel-head">
        <span class="sb-tel-status"><span class="{beacon_cls}"></span>{idx_txt}</span>
      </div>
      <div class="sb-tel-metrics">
        <div class="sb-tel-cell"><span class="sb-tel-num">{len(summary['documents'])}</span><span class="sb-tel-lbl">规程</span></div>
        <div class="sb-tel-cell"><span class="sb-tel-num">{summary['total_pages']}</span><span class="sb-tel-lbl">页数</span></div>
        <div class="sb-tel-cell"><span class="sb-tel-num">{summary['total_chunks']}</span><span class="sb-tel-lbl">条目</span></div>
      </div>
      <div class="sb-tel-bar" title="表行 {tbl_pct}% / 正文 {txt_pct}%">
        <div class="sb-tel-bar-tbl" style="width:{tbl_pct}%"></div>
        <div class="sb-tel-bar-txt" style="width:{txt_pct}%"></div>
      </div>
      <div class="sb-tel-model">
        <span>模型</span>
        <strong title="{html.escape(model_name or '未配置')}">{html.escape(model_name or '未配置')}</strong>
      </div>
    </div>"""


def _render_stage_header(tab_id, summary):
    title = NAV_TITLES.get(tab_id, NAV_TITLES["qa"])
    snap = summary["snapshot"] or "未建库"
    return (
        f'<header class="stage-header">'
        f'<h1 class="stage-title">{html.escape(title)}</h1>'
        f'<span class="stage-snap">快照 {html.escape(snap)}</span>'
        f'</header>'
    )


def _format_evidence_body(text: str, is_table: bool) -> str:
    """Format pipe-delimited table rows as a 2-column tooling datasheet."""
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
    items = []
    for k, v in grouped.items():
        is_num = _NUM_SPEC_RE.match(v) or any(t in k.lower() for t in ("vc", "f (", "ap", "硬度", "进给", "速度", "深度"))
        v_cls = "kv-v num-spec" if is_num else "kv-v"
        items.append(f'<div class="kv-item"><span class="kv-k">{html.escape(k)}</span><span class="{v_cls}">{html.escape(v)}</span></div>')
    head = f'<div class="kv-title">{html.escape(title)}</div>' if title else ""
    return f'<div class="kv-card">{head}<div class="kv-grid">{"".join(items)}</div></div>'


def _render_kb_kpis(summary):
    total = max(1, summary["total_chunks"])
    tbl_ratio = round(summary["table_rows"] / total * 100, 1)
    return f"""<div class="kpi-grid">
      <div class="kpi-box">
        <div class="kpi-top"><span class="kpi-label">工艺规程</span><span class="kpi-ico c1">{ICO_DB}</span></div>
        <div class="kpi-val-row"><span class="kpi-value">{len(summary['documents'])}</span><span class="kpi-unit">份</span></div>
        <div class="kpi-sub">已入库文档</div>
      </div>
      <div class="kpi-box">
        <div class="kpi-top"><span class="kpi-label">覆盖页数</span><span class="kpi-ico c2">{ICO_VIEWPORT}</span></div>
        <div class="kpi-val-row"><span class="kpi-value">{summary['total_pages']}</span><span class="kpi-unit">页</span></div>
        <div class="kpi-sub">页码级溯源</div>
      </div>
      <div class="kpi-box">
        <div class="kpi-top"><span class="kpi-label">正文切片</span><span class="kpi-ico c3">{ICO_CHAT}</span></div>
        <div class="kpi-val-row"><span class="kpi-value">{summary['text_chunks']}</span><span class="kpi-unit">块</span></div>
        <div class="kpi-sub">500 字滑窗</div>
      </div>
      <div class="kpi-box">
        <div class="kpi-top"><span class="kpi-label">参数表行</span><span class="kpi-ico c4">{ICO_SHIELD}</span></div>
        <div class="kpi-val-row"><span class="kpi-value">{summary['table_rows']}</span><span class="kpi-unit">行</span></div>
        <div class="kpi-sub">占比 {tbl_ratio}%</div>
      </div>
    </div>"""


def _render_kb_table(summary):
    if not summary["documents"]:
        return '<p class="evidence-empty">知识库为空，请在右侧导入工艺 PDF。</p>'
    rows = []
    for doc in summary["documents"]:
        tot = max(1, doc["total_chunks"])
        t_pct = round(doc["table_rows"] / tot * 100, 1)
        x_pct = round(100.0 - t_pct, 1)
        pg_str = _format_pages(doc["pages"])
        rows.append(
            f"<tr><td><div class='doc-cell'><span class='pdf-chip'>PDF</span>"
            f"<span class='doc-name' title='{html.escape(doc['source'])}'>{html.escape(doc['source'])}</span></div></td>"
            f"<td><div class='page-meta'><span class='page-count'>{doc['page_count']} 页</span>"
            f"<span class='page-range' title='页码：{html.escape(pg_str)}'>p.{html.escape(pg_str)}</span></div></td>"
            f"<td class='nowrap'><span class='comp-bar' title='表行 {doc['table_rows']} / 正文 {doc['text_chunks']}'>"
            f"<span class='comp-tbl' style='width:{t_pct}%'></span><span class='comp-txt' style='width:{x_pct}%'></span></span></td>"
            f"<td class='num'>{doc['text_chunks']}</td>"
            f"<td class='num'>{doc['table_rows']}</td>"
            f"<td class='num'><strong>{doc['total_chunks']}</strong></td></tr>"
        )
    return (
        '<div class="table-wrap"><div class="table-scroll"><table class="data-table compact"><thead><tr>'
        "<th>规程文档</th><th>页数与范围</th><th>结构</th><th class='num'>正文</th><th class='num'>表行</th><th class='num'>合计</th>"
        "</tr></thead><tbody>" + "".join(rows) + "</tbody></table></div></div>"
    )


def _render_trace(result):
    trace = result.get("trace") or {}
    sec = result.get("seconds") or {}
    mode_name = dict((v, k) for k, v in MODE_CHOICES).get(trace.get("mode"), trace.get("mode", ""))
    t_rw = float(sec.get("rewrite", 0.0))
    t_rt = float(sec.get("retrieve", 0.0))
    t_gn = float(sec.get("generate", 0.0))
    t_sum = max(0.001, t_rw + t_rt + t_gn)
    p_rw = round(t_rw / t_sum * 100, 1)
    p_rt = round(t_rt / t_sum * 100, 1)
    p_gn = max(0.0, round(100.0 - p_rw - p_rt, 1))

    gate_html = ""
    if trace.get("gated_out"):
        gate_html = (
            f'<div class="query-notice" style="margin-bottom:10px">'
            f'低分早退拦截：最高分 {trace.get("top_score")} &lt; {trace.get("threshold")}，已跳过生成。</div>'
        )
    latency_html = f"""<div class="latency-box">
      <div class="latency-top">
        <span style="font-size:12px;font-weight:600;color:#334155">{html.escape(str(mode_name))}</span>
        <span class="latency-total">{sec.get("total", 0):.2f}s</span>
      </div>
      <div class="latency-track">
        <div class="lat-seg-rw" style="width:{p_rw}%"></div>
        <div class="lat-seg-rt" style="width:{p_rt}%"></div>
        <div class="lat-seg-gn" style="width:{p_gn}%"></div>
      </div>
      <div class="latency-legend">
        <span><i class="leg-dot" style="background:#94a3b8"></i>改写 {t_rw:.2f}s</span>
        <span><i class="leg-dot" style="background:#2563eb"></i>检索 {t_rt:.2f}s</span>
        <span><i class="leg-dot" style="background:#10b981"></i>生成 {t_gn:.2f}s</span>
      </div>
    </div>"""

    rewritten_html = ""
    if result.get("standalone") and result.get("standalone") != result.get("question"):
        rewritten_html = (
            f'<div class="info-notice" style="margin-bottom:10px">'
            f'<strong>独立问句：</strong>{html.escape(result["standalone"])}</div>'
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
            bar_html = ""
            if c.get("rerank_score") is not None:
                sc = float(c["rerank_score"])
                primary = f"{sc:.4f}"
                pct = max(4, min(100, round(sc * 100)))
                bar_html = f'<div class="score-bar-track"><div class="score-bar-fill" style="width:{pct}%"></div></div>'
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
                f"<td class='num'><strong>{primary}</strong><span style='color:#64748b;font-size:10.5px'>{rrf_part}</span>{bar_html}</td></tr>"
            )
        table = (
            '<div class="table-wrap"><div class="table-scroll"><table class="data-table compact"><thead><tr>'
            "<th>#</th><th>来源</th><th class='num'>召回</th><th class='num'>精排 (RRF)</th>"
            "</tr></thead><tbody>" + "".join(rows) + "</tbody></table></div></div>"
        )
    return gate_html + latency_html + rewritten_html + table


def _render_health_matrix(cfg_dict, statuses=None):
    items = statuses or [
        ("向量嵌入", cfg_dict.get("EMBED_MODEL", "BAAI/bge-m3"), "idle", "待检测", ""),
        ("交叉重排", cfg_dict.get("RERANK_MODEL", "BAAI/bge-reranker-v2-m3"), "idle", "待检测", ""),
        ("工艺生成", cfg_dict.get("USTC_MODEL", "qwen3.8-flash-next"), "idle", "待检测", ""),
    ]
    tiles = []
    for name, model_id, state, badge, msg in items:
        msg_html = f'<div class="health-msg">{html.escape(msg)}</div>' if msg else ""
        tiles.append(
            f'<div class="health-tile {state}">'
            f'<div class="health-head"><span class="health-name">{html.escape(name)}</span>'
            f'<span class="health-pill">{html.escape(badge)}</span></div>'
            f'<div class="health-model" title="{html.escape(model_id)}">{html.escape(model_id)}</div>'
            f'{msg_html}</div>'
        )
    return '<div class="health-grid">' + "".join(tiles) + "</div>"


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
            f'<div class="pdf-link-row"><a class="pdf-btn" href="/gradio_api/file={quote(str(pdf_path))}#page={page}" target="_blank">打开原 PDF 第 {page} 页 ↗</a></div>'
            if pdf_path.is_file()
            else '<div class="pdf-link-row" style="font-size:11.5px;color:#64748b">本地未附同名 PDF</div>'
        )
        body_html = _format_evidence_body(ref["text"], is_tbl)
        sources.append(
            f'<details open><summary><span class="ref-badge">{int(key):02d}</span>'
            f'<span>{html.escape(name)} · 第 {page} 页</span>{loc_tag}</summary>'
            f"{link}{body_html}</details>"
        )
    turns = (history + [{"问题": result["standalone"], "答案": text}])[-3:]
    messages = list(messages or []) + [{"role": "user", "content": question}, {"role": "assistant", "content": text}]
    ev_html = "".join(sources) or '<p class="evidence-empty">本次回复未引用具体手册条目（已触发缺口提示或安全拦截）。</p>'
    return "", turns, messages, ev_html, _render_trace(result), result, ""


def export_qa(last_result):
    if not last_result:
        raise gr.Error("当前没有可导出的问答记录，请先提交一次查询。")
    out_dir = ROOT / "output/exports"
    out_dir.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=out_dir, prefix="craft-qa-", suffix=".md", encoding="utf-8", delete=False) as f:
        f.write(answer_markdown(last_result))
        return gr.update(value=f.name, visible=True)


def refresh_kb(active_tab, settings=None):
    summary = library_summary()
    with use_settings(settings):
        model_name = config().get("USTC_MODEL", "")
    choices = [d["source"] for d in summary["documents"]]
    return (
        _render_sidebar_telemetry(summary, model_name),
        _render_stage_header(active_tab or "kb", summary),
        _render_kb_kpis(summary),
        _render_kb_table(summary),
        gr.update(choices=choices, value=choices[0] if choices else None),
    )


def handle_preview_pdf(pdf_file, page_spec):
    if not pdf_file:
        return '<div role="alert" class="query-notice">请先选择文本型 PDF 文件。</div>', EMPTY_PREVIEW
    try:
        pages = parse_page_spec(page_spec)
        res = preview_pdf(Path(pdf_file), pages)
    except Exception as exc:
        return f'<div role="alert" class="query-notice">解析失败：{html.escape(str(exc))}</div>', EMPTY_PREVIEW
    chunks = res["chunks"]
    n_text = sum(c["kind"] == "text" for c in chunks)
    n_rows = sum(c["kind"] == "table_row" for c in chunks)
    warnings = [f"第 {p['page']} 页无文字层" for p in res["pages"] if p.get("warnings")]
    warn_html = f'<div class="query-notice" style="margin-top:8px">{"；".join(warnings)}</div>' if warnings else ""
    notice = (
        f'<div class="info-notice">解析完成：{len(res["pages"])} 页 · {n_text} 正文切片 · {n_rows} 参数表行（尚未写库）。</div>'
        + warn_html
    )
    sample_cards = []
    for idx, c in enumerate(chunks[:6], 1):
        is_tbl = c["kind"] == "table_row"
        tag = "表行" if is_tbl else "正文"
        body = _format_evidence_body(c["text"][:320], is_tbl)
        sample_cards.append(
            f'<details{" open" if idx == 1 else ""}><summary><span class="ref-badge">{idx:02d}</span>'
            f'<span>第 {c["page"]} 页 · {html.escape(c["section"])}</span>'
            f'<span class="loc-badge">{tag}</span></summary>{body}</details>'
        )
    if len(chunks) > 6:
        sample_cards.append(f'<p style="font-size:12px;color:#64748b;margin:4px 0 0">仅预览前 6 条，共 {len(chunks)} 条。</p>')
    return notice, '<div id="evidence">' + ("".join(sample_cards) or EMPTY_PREVIEW) + "</div>"


def handle_ingest_pdf(pdf_file, page_spec, bm25_only, active_tab, settings=None):
    if not pdf_file:
        notice = '<div role="alert" class="query-notice">请先选择文本型 PDF 文件。</div>'
        return notice, gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip()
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
        return f'<div role="alert" class="query-notice">入库失败：{html.escape(msg)}</div>', gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip()
    notice = (
        f'<div class="info-notice">入库完成：新增 {info["added_pages"]} 页 / {info["added_chunks"]} 条目'
        f'（当前总计 {info["total_chunks"]} 条 · 快照 {html.escape(info["snapshot"])}）。</div>'
    )
    sb_tel, stg_hd, kpis, table, dropdown = refresh_kb(active_tab, settings)
    return notice, sb_tel, stg_hd, kpis, table, dropdown


def handle_remove_doc(source_name, active_tab, settings=None):
    if not source_name:
        return '<div role="alert" class="query-notice">请选择需移除的文档。</div>', gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip()
    try:
        info = remove_source(source_name)
    except Exception as exc:
        return f'<div role="alert" class="query-notice">{html.escape(str(exc))}</div>', gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip()
    notice = f'<div class="info-notice">已移除 {html.escape(source_name)}（减少 {info["removed_chunks"]} 条，剩余 {info["total_chunks"]} 条）。</div>'
    sb_tel, stg_hd, kpis, table, dropdown = refresh_kb(active_tab, settings)
    return notice, sb_tel, stg_hd, kpis, table, dropdown


def generate(sample_choice, dxf, config_text, nc_mode, settings=None):
    try:
        if sample_choice == "__upload__":
            if not dxf:
                raise ValueError("已选择自定义上传，请先上传毫米级 DXF 文件。")
            drawing_path = Path(dxf)
        else:
            drawing_path = EXAMPLES / sample_choice
        setup_obj = Setup.model_validate_json(config_text)
        with use_settings(settings):
            path = export(drawing_path, setup_obj, ROOT / "output/jobs", mode=nc_mode)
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
    max_ap = max((float(p.get("ap_mm", 0)) for p in passes_detail), default=0.0)
    vc_vals = [float(p.get("vc_m_min", 0)) for p in passes_detail]
    vc_span = f"{min(vc_vals):.0f}–{max(vc_vals):.0f}" if vc_vals else "—"
    lim_vc = f"{limits['vc_m_min'][0]:g}–{limits['vc_m_min'][1]:g}" if limits else "—"
    lim_f = f"{limits['feed_mm_rev'][0]:g}–{limits['feed_mm_rev'][1]:g}" if limits else "—"
    lim_ap = f"{limits['ap_mm'][0]:g}–{limits['ap_mm'][1]:g}" if limits else "—"

    dro_html = f"""<div class="dro-strip">
      <div class="dro-cell">
        <div class="dro-k"><span>主轴转速</span><span class="dro-ok">G97</span></div>
        <div class="dro-v">{setup_obj.rpm}<span>rpm</span></div>
        <div class="dro-ref">粗 {n_rough} / 精 {n_fin} 刀</div>
      </div>
      <div class="dro-cell pass">
        <div class="dro-k"><span>线速度 vc</span><span class="dro-ok">PASS</span></div>
        <div class="dro-v">{vc_span}<span>m/min</span></div>
        <div class="dro-ref">规范 {lim_vc}</div>
      </div>
      <div class="dro-cell pass">
        <div class="dro-k"><span>进给量 f</span><span class="dro-ok">PASS</span></div>
        <div class="dro-v">{setup_obj.feed_mm_rev:g}<span>mm/r</span></div>
        <div class="dro-ref">规范 {lim_f}</div>
      </div>
      <div class="dro-cell pass">
        <div class="dro-k"><span>切深 ap</span><span class="dro-ok">PASS</span></div>
        <div class="dro-v">{max_ap:g}<span>mm</span></div>
        <div class="dro-ref">规范 {lim_ap}</div>
      </div>
    </div>
    <div class="info-notice" style="margin-top:10px">
      <strong>规范核验通过</strong> · {html.escape(card_data["source"])} 第 {card_data["page"]} 页（表 {html.escape(str(card_data["table"]))} 第 {card_data["row"]} 行）
    </div>"""
    return (
        svg_html,
        dro_html,
        gr.update(value=nc_text, visible=True),
        gr.update(value=str(path / "O0701.nc"), visible=True),
        gr.update(value=str(path / "工序卡.json"), visible=True),
    )


_PREFERRED_MODELS = {
    "chat": (
        "qwen3.8-flash-next",
        "glm-5.3-flash",
        "Qwen/Qwen2.5-7B-Instruct",
        "zai-org/GLM-5.3-Flash",
        "deepseek-ai/DeepSeek-V4-Flash",
        "deepseek-flash-3",
    ),
    "rerank": (
        "BAAI/bge-reranker-v2-m3",
        "Pro/BAAI/bge-reranker-v2-m3",
        "Qwen/Qwen3-Reranker-8B",
    ),
}


def handle_fetch_models(prior, base_url, api_key, current_val, role="USTC", kind="chat"):
    try:
        models = fetch_available_models(config(), prior, base_url, api_key, role=role, kind=kind)
    except Exception as exc:
        msg = str(exc) if isinstance(exc, ValueError) else explain(exc)
        return gr.skip(), f'<div role="alert" class="query-notice">拉取模型失败：{html.escape(msg)}</div>'
    selected = current_val if current_val in models else None
    if not selected:
        for pref in _PREFERRED_MODELS.get(kind, ()):
            if pref in models:
                selected = pref
                break
    selected = selected or models[0]
    label = "生成模型" if kind == "chat" else "重排模型"
    notice = f'<div class="info-notice">已拉取 <strong>{len(models)}</strong> 个可用{label}，当前选中 <strong>{html.escape(selected)}</strong>，点击「应用配置」生效。</div>'
    return gr.update(choices=models, value=selected), notice


def handle_switch_provider(prior, target_base, current_val):
    dropdown_upd, notice = handle_fetch_models(prior, target_base, "", current_val, role="USTC", kind="chat")
    return target_base, "", dropdown_upd, notice


def apply_settings(active_tab, previous, *fields):
    try:
        values = select_settings(config(), previous, *fields)
    except ValueError as exc:
        raise gr.Error(str(exc)) from None
    summary = library_summary()
    merged = {**config(), **values}
    notice = f'<div class="info-notice">配置已生效：生成 <strong>{html.escape(values["USTC_MODEL"])}</strong> · 重排 <strong>{html.escape(values["RERANK_MODEL"])}</strong></div>'
    return (
        values,
        "",
        "",
        notice,
        _render_health_matrix(merged),
        _render_sidebar_telemetry(summary, values["USTC_MODEL"]),
        _render_stage_header(active_tab or "cfg", summary),
    )


def check_services(previous, *fields):
    try:
        values = select_settings(config(), previous, *fields)
    except ValueError as exc:
        raise gr.Error(str(exc)) from None
    merged = {**config(), **values}
    statuses = []
    with use_settings(values), httpx.Client(timeout=12) as client:
        checks = [
            ("向量嵌入", merged.get("EMBED_MODEL", ""), lambda: vectors(client, config(), ["连接测试"])),
            ("交叉重排", merged.get("RERANK_MODEL", ""), lambda: rerank("车削", [{"source": "测试", "page": 1, "text": "车削工序"}], 1)),
            ("工艺生成", merged.get("USTC_MODEL", ""), lambda: model_chat([{"role": "user", "content": "Return a JSON object with the key ok."}])),
        ]
        for name, model_id, fn in checks:
            t0 = time.perf_counter()
            try:
                if not fn():
                    raise ValueError("空响应")
                dt = time.perf_counter() - t0
                statuses.append((name, model_id, "ok", f"正常 · {dt:.2f}s", ""))
            except Exception as exc:
                statuses.append((name, model_id, "err", "连接异常", explain(exc)))
    ok_n = sum(1 for s in statuses if s[2] == "ok")
    banner = (
        '<div class="info-notice">3 项核心服务连通性检测全部通过。</div>'
        if ok_n == 3
        else f'<div class="query-notice">连通性检测完成：{ok_n}/3 项正常，请核对异常项配置。</div>'
    )
    return banner, _render_health_matrix(merged, statuses)


def switch_view(target_id, settings=None):
    summary = library_summary()

    def _cls(key, icon_cls):
        return ["nav-btn", icon_cls, "nav-active"] if key == target_id else ["nav-btn", icon_cls]

    return (
        target_id,
        gr.update(selected=target_id),
        _render_stage_header(target_id, summary),
        gr.update(elem_classes=_cls("qa", "nav-qa")),
        gr.update(elem_classes=_cls("nc", "nav-nc")),
        gr.update(elem_classes=_cls("kb", "nav-kb")),
        gr.update(elem_classes=_cls("cfg", "nav-cfg")),
    )


def create_app():
    defaults = config()
    init_summary = library_summary()
    init_docs = [d["source"] for d in init_summary["documents"]]
    init_model = defaults.get("USTC_MODEL", "")
    init_rerank = defaults.get("RERANK_MODEL", "")
    init_chat_choices = [m for m in [init_model] if m]
    init_rerank_choices = [m for m in [init_rerank] if m]

    with gr.Blocks(title="CraftRAG · 企业工艺智库", analytics_enabled=False) as ui:
        settings = gr.State({})
        active_tab = gr.State("qa")

        with gr.Row(elem_id="app-shell"):
            # ==================== LEFT VERTICAL NAVIGATION SIDEBAR ====================
            with gr.Column(elem_id="sidebar", scale=0, min_width=236):
                gr.HTML(_render_sidebar_brand())
                gr.HTML('<div class="sb-group-label">工作台</div>')
                nav_qa = gr.Button("工艺检索与问答", elem_classes=["nav-btn", "nav-qa", "nav-active"])
                nav_nc = gr.Button("数控工艺与编程", elem_classes=["nav-btn", "nav-nc"])
                gr.HTML('<div class="sb-group-label">系统</div>')
                nav_kb = gr.Button("工艺知识库", elem_classes=["nav-btn", "nav-kb"])
                nav_cfg = gr.Button("系统与模型配置", elem_classes=["nav-btn", "nav-cfg"])
                gr.HTML('<div class="sb-spacer"></div>')
                sb_telemetry = gr.HTML(_render_sidebar_telemetry(init_summary, init_model))

            # ==================== RIGHT FLUID WORKSPACE ====================
            with gr.Column(elem_id="main-stage", scale=1):
                stage_header = gr.HTML(_render_stage_header("qa", init_summary))

                with gr.Tabs(elem_id="workspace-tabs", selected="qa") as tabs:
                    # ---------- VIEW 1: 工艺检索与问答 ----------
                    with gr.Tab("工艺检索与问答", id="qa"):
                        state = gr.State([])
                        last_result = gr.State(None)
                        with gr.Row(elem_classes="bench-row"):
                            with gr.Column(scale=13, elem_classes="work-card"):
                                gr.HTML(_panel_hd("对话与检索", ICO_CHAT))
                                with gr.Row(elem_classes="qa-toolbar"):
                                    mode = gr.Dropdown(
                                        choices=MODE_CHOICES,
                                        value="rerank",
                                        label="检索策略",
                                        scale=3,
                                        min_width=180,
                                    )
                                    export_btn = gr.Button("导出报告", scale=0, min_width=90)
                                    clear = gr.Button("新会话", scale=0, min_width=74)
                                chat = gr.Chatbot(
                                    show_label=False,
                                    height=355,
                                    buttons=["copy"],
                                    elem_classes="chat-stream",
                                    placeholder="输入切削参数、机床选型或编程规范问题，支持连续追问。",
                                )
                                with gr.Row(elem_classes="qa-composer"):
                                    q = gr.Textbox(
                                        show_label=False,
                                        placeholder="输入工艺问题或追问，按 Enter 发送…",
                                        lines=1,
                                        max_lines=4,
                                        scale=5,
                                    )
                                    submit = gr.Button("发送查询", variant="primary", scale=1, min_width=96)
                                notice = gr.HTML(elem_id="query-notice")
                                exported_file = gr.File(
                                    label="导出报告 (.md)",
                                    interactive=False,
                                    visible=False,
                                    elem_classes="download-card",
                                )
                                with gr.Row(elem_classes="prompt-bar"):
                                    for label, prompt_text in QUICK_PROMPTS:
                                        chip = gr.Button(label, size="sm", elem_classes="prompt-chip", scale=1)
                                        chip.click(lambda t=prompt_text: t, outputs=[q], api_name=False)

                            with gr.Column(scale=8, elem_classes="work-card"):
                                gr.HTML(_panel_hd("引用溯源", ICO_SHIELD, tone="emerald"))
                                evidence = gr.HTML(EMPTY_EVIDENCE, elem_id="evidence")
                                with gr.Accordion("检索追踪与耗时", open=False, elem_classes="clean-accordion"):
                                    trace_html = gr.HTML(EMPTY_TRACE)
                                with gr.Accordion("原始 JSON", open=False, elem_classes="clean-accordion"):
                                    details = gr.JSON(label="JSON")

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

                    # ---------- VIEW 2: 数控工艺与编程 ----------
                    with gr.Tab("数控工艺与编程", id="nc"):
                        with gr.Row(elem_classes="bench-row"):
                            with gr.Column(scale=9, elem_classes="work-card"):
                                gr.HTML(_panel_hd("轮廓与工况参数", ICO_CNC))
                                preset_job = gr.Dropdown(
                                    choices=list(JOB_PRESETS.keys()),
                                    value=list(JOB_PRESETS.keys())[0],
                                    label="工况预设",
                                )
                                sample_select = gr.Dropdown(
                                    choices=SAMPLE_CHOICES,
                                    value="两阶外圆.dxf",
                                    label="轮廓样件",
                                )
                                nc_mode = gr.Dropdown(
                                    choices=[("混合召回 + 重排序", "rerank"), ("BM25 离线检索", "bm25")],
                                    value="rerank",
                                    label="参数检索模式",
                                )
                                with gr.Accordion("自定义毫米 DXF", open=False, elem_classes="clean-accordion"):
                                    drawing = gr.File(label="TURN_PROFILE DXF", file_types=[".dxf"], elem_classes="upload-dropzone")
                                setup = gr.Textbox(
                                    label="工单配置（JSON）",
                                    lines=9,
                                    elem_classes="json-editor",
                                    value=_pretty_json_file(EXAMPLES / "教学工单.json"),
                                )
                                button = gr.Button("校验参数并生成 NC", variant="primary")
                                gr.HTML(
                                    '<div class="boundary-callout">'
                                    "适用边界：Haas 两轴毫米外圆车削（G54 · T0101 · 直径编程），上机前须经控制器复核。</div>"
                                )

                            with gr.Column(scale=13, elem_classes="work-card"):
                                gr.HTML(_panel_hd("刀路仿真与数控程序", ICO_VIEWPORT, tone="slate"))
                                svg_view = gr.HTML(EMPTY_SVG)
                                nc_evidence = gr.HTML()
                                nc_code_view = gr.Code(
                                    label="数控程序（O0701.nc）",
                                    language=None,
                                    interactive=False,
                                    visible=False,
                                    lines=14,
                                    elem_classes="code-surface",
                                )
                                with gr.Row():
                                    code = gr.File(label="下载程序（O0701.nc）", interactive=False, visible=False, elem_classes="download-card")
                                    card = gr.File(label="下载工序卡（JSON）", interactive=False, visible=False, elem_classes="download-card")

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

                    # ---------- VIEW 3: 工艺知识库 ----------
                    with gr.Tab("工艺知识库", id="kb"):
                        kb_kpis = gr.HTML(_render_kb_kpis(init_summary))
                        with gr.Row(elem_classes="bench-row equal-row"):
                            with gr.Column(scale=13, elem_classes="work-card"):
                                with gr.Row(elem_classes="panel-hd-row"):
                                    gr.HTML(_panel_hd("规程资产清单", ICO_DB))
                                    kb_refresh = gr.Button("刷新", size="sm", scale=0, min_width=68)
                                kb_table = gr.HTML(_render_kb_table(init_summary))
                                with gr.Accordion("移除规程文档", open=False, elem_classes="clean-accordion"):
                                    with gr.Row(elem_classes="qa-toolbar"):
                                        remove_dropdown = gr.Dropdown(
                                            choices=init_docs,
                                            value=init_docs[0] if init_docs else None,
                                            label="选择文档",
                                            scale=3,
                                        )
                                        remove_btn = gr.Button("移除", scale=1)

                            with gr.Column(scale=8, elem_classes="work-card"):
                                gr.HTML(_panel_hd("导入 PDF 规程", ICO_UPLOAD, tone="slate"))
                                pdf_upload = gr.File(label="工艺规程 PDF", file_types=[".pdf"], elem_classes="upload-dropzone")
                                page_spec = gr.Textbox(
                                    label="页码范围（选填）",
                                    placeholder="留空解析整本；示例：19 或 1-5,19",
                                )
                                bm25_only_chk = gr.Checkbox(
                                    label="仅构建 BM25 稀疏索引",
                                    value=False,
                                )
                                with gr.Row():
                                    preview_btn = gr.Button("解析预览", scale=1)
                                    ingest_btn = gr.Button("增量入库", variant="primary", scale=1)
                                kb_notice = gr.HTML()
                                kb_preview = gr.HTML(EMPTY_PREVIEW)

                        kb_refresh.click(
                            refresh_kb,
                            inputs=[active_tab, settings],
                            outputs=[sb_telemetry, stage_header, kb_kpis, kb_table, remove_dropdown],
                            api_name=False,
                        )
                        preview_btn.click(handle_preview_pdf, [pdf_upload, page_spec], [kb_notice, kb_preview], api_name=False)
                        ingest_btn.click(
                            handle_ingest_pdf,
                            [pdf_upload, page_spec, bm25_only_chk, active_tab, settings],
                            [kb_notice, sb_telemetry, stage_header, kb_kpis, kb_table, remove_dropdown],
                            api_name=False,
                        )
                        remove_btn.click(
                            handle_remove_doc,
                            [remove_dropdown, active_tab, settings],
                            [kb_notice, sb_telemetry, stage_header, kb_kpis, kb_table, remove_dropdown],
                            api_name=False,
                        )

                    # ---------- VIEW 4: 系统与模型配置 ----------
                    with gr.Tab("系统与模型配置", id="cfg"):
                        with gr.Row(elem_classes="bench-row equal-row"):
                            with gr.Column(elem_classes="work-card"):
                                gr.HTML(_panel_hd("生成模型（LLM）", ICO_CPU))
                                base = gr.Textbox(label="API 基础地址", value=defaults.get("USTC_API_BASE"))
                                key = gr.Textbox(
                                    label="API Key",
                                    type="password",
                                    placeholder="留空沿用同地址已存密钥",
                                )
                                with gr.Row(elem_classes="qa-toolbar"):
                                    model = gr.Dropdown(
                                        choices=init_chat_choices,
                                        value=init_model,
                                        allow_custom_value=True,
                                        filterable=True,
                                        label="可用模型（可拉取或直接输入）",
                                        scale=4,
                                        min_width=180,
                                    )
                                    fetch_llm_btn = gr.Button("拉取模型", scale=0, min_width=92)
                                with gr.Row(elem_classes="prompt-bar cols-2"):
                                    sw_ustc = gr.Button("中科大接口并拉取", size="sm", elem_classes="prompt-chip", scale=1)
                                    sw_sf = gr.Button("硅基流动接口并拉取", size="sm", elem_classes="prompt-chip", scale=1)

                            with gr.Column(elem_classes="work-card"):
                                gr.HTML(_panel_hd("向量与重排", ICO_DB, tone="slate"))
                                search_base = gr.Textbox(
                                    label="API 基础地址", value=defaults.get("SILICONFLOW_API_BASE")
                                )
                                search_key = gr.Textbox(
                                    label="API Key",
                                    type="password",
                                    placeholder="留空沿用同地址已存密钥",
                                )
                                with gr.Row(elem_classes="qa-toolbar"):
                                    ranker = gr.Dropdown(
                                        choices=init_rerank_choices,
                                        value=init_rerank,
                                        allow_custom_value=True,
                                        filterable=True,
                                        label="重排序模型（可拉取或直接输入）",
                                        scale=4,
                                        min_width=180,
                                    )
                                    fetch_rr_btn = gr.Button("拉取模型", scale=0, min_width=92)
                                gr.Textbox(
                                    label="向量模型（只读）",
                                    value=defaults.get("EMBED_MODEL"),
                                    interactive=False,
                                )

                        with gr.Column(elem_classes="work-card"):
                            with gr.Row(elem_classes="panel-hd-row"):
                                gr.HTML(_panel_hd("连通性诊断", ICO_PULSE, tone="emerald"))
                                test = gr.Button("测试连通性", scale=0, min_width=108)
                                apply = gr.Button("应用配置", variant="primary", scale=0, min_width=100)
                            cfg_notice = gr.HTML()
                            health_matrix = gr.HTML(_render_health_matrix(defaults))

                        ustc_default_base = "https://api.llm.ustc.edu.cn/v1"
                        sf_default_base = defaults.get("SILICONFLOW_API_BASE", "https://api.siliconflow.cn/v1")

                        fetch_llm_btn.click(
                            lambda s, b, k, cur: handle_fetch_models(s, b, k, cur, role="USTC", kind="chat"),
                            inputs=[settings, base, key, model],
                            outputs=[model, cfg_notice],
                            api_name=False,
                        )
                        fetch_rr_btn.click(
                            lambda s, b, k, cur: handle_fetch_models(s, b, k, cur, role="SILICONFLOW", kind="rerank"),
                            inputs=[settings, search_base, search_key, ranker],
                            outputs=[ranker, cfg_notice],
                            api_name=False,
                        )
                        sw_ustc.click(
                            lambda s, cur: handle_switch_provider(s, ustc_default_base, cur),
                            inputs=[settings, model],
                            outputs=[base, key, model, cfg_notice],
                            api_name=False,
                        )
                        sw_sf.click(
                            lambda s, cur: handle_switch_provider(s, sf_default_base, cur),
                            inputs=[settings, model],
                            outputs=[base, key, model, cfg_notice],
                            api_name=False,
                        )
                        apply.click(
                            apply_settings,
                            [active_tab, settings, base, model, key, search_base, ranker, search_key],
                            [settings, key, search_key, cfg_notice, health_matrix, sb_telemetry, stage_header],
                            api_name=False,
                        )
                        test.click(
                            check_services,
                            [settings, base, model, key, search_base, ranker, search_key],
                            [cfg_notice, health_matrix],
                            api_name=False,
                        )

        # ==================== WIRE VERTICAL SIDEBAR NAVIGATION ====================
        nav_outputs = [active_tab, tabs, stage_header, nav_qa, nav_nc, nav_kb, nav_cfg]
        nav_qa.click(lambda s: switch_view("qa", s), inputs=[settings], outputs=nav_outputs, api_name=False)
        nav_nc.click(lambda s: switch_view("nc", s), inputs=[settings], outputs=nav_outputs, api_name=False)
        nav_kb.click(lambda s: switch_view("kb", s), inputs=[settings], outputs=nav_outputs, api_name=False)
        nav_cfg.click(lambda s: switch_view("cfg", s), inputs=[settings], outputs=nav_outputs, api_name=False)

    return ui


def launch(port=None):
    no_proxy = os.environ.get("NO_PROXY") or os.environ.get("no_proxy") or ""
    existing = {h.strip() for h in no_proxy.split(",") if h.strip()}
    existing.update({"127.0.0.1", "localhost"})
    os.environ["NO_PROXY"] = os.environ["no_proxy"] = ",".join(sorted(existing))
    theme = gr.themes.Base(
        primary_hue="blue",
        neutral_hue="slate",
        font=["Avenir Next", "SF Pro Display", "PingFang SC", "Hiragino Sans GB", "sans-serif"],
    ).set(
        body_background_fill="#f7f8fb",
        block_background_fill="#ffffff",
        block_border_color="#e5eaf2",
        block_shadow="none",
        input_background_fill="#ffffff",
        input_border_color="#d1d9e6",
        input_border_width="1px",
        button_primary_background_fill="#2563eb",
        button_primary_background_fill_hover="#1d4ed8",
        button_primary_text_color="#ffffff",
        button_secondary_background_fill="#ffffff",
        button_secondary_border_color="#d1d9e6",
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
