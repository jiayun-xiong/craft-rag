"""Enterprise industrial Gradio workbench with vertical sidebar navigation and precision widgets."""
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
from src.model_settings import explain, select_settings, use_settings
from src.nc.turning import Setup
from src.retrieval.chunks import parse_page_spec
from src.retrieval.rerank import rerank
from src.retrieval.store import ROOT, config, library_summary, vectors

PDFS = ROOT / "data/raw_pdfs"
EXAMPLES = ROOT / "examples"
ASSETS = ROOT / "assets"

NAV_META = {
    "qa": ("智能工作台", "工艺检索与问答", "多路混合重排 · 逐条绑定手册原页与表格行 · 缺依据自动拒答"),
    "nc": ("智能工作台", "数控工艺与编程", "动态核对原厂切削规范 · 分层粗精规划 · 理想刀尖二维仿真"),
    "kb": ("资产与运维", "工艺知识库", "双索引快照原子发布 · PDF 解析预览与向量复用式增量建库"),
    "cfg": ("资产与运维", "系统与模型配置", "会话级模型热切换 · 向量 / 重排 / 生成三引擎实时连通性诊断"),
}

ICO_CHAT = (
    '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" '
    'stroke-linecap="round" stroke-linejoin="round"><path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/>'
    '<path d="M8 9h8"/><path d="M8 13h5"/></svg>'
)
ICO_SHIELD = (
    '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" '
    'stroke-linecap="round" stroke-linejoin="round"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>'
    '<path d="m9 12 2 2 4-4"/></svg>'
)
ICO_DB = (
    '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" '
    'stroke-linecap="round" stroke-linejoin="round"><ellipse cx="12" cy="5" rx="9" ry="3"/>'
    '<path d="M3 5v14c0 1.66 4 3 9 3s9-1.34 9-3V5"/><path d="M3 12c0 1.66 4 3 9 3s9-1.34 9-3"/></svg>'
)
ICO_UPLOAD = (
    '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" '
    'stroke-linecap="round" stroke-linejoin="round"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/>'
    '<polyline points="17 8 12 3 7 8"/><line x1="12" y1="3" x2="12" y2="15"/></svg>'
)
ICO_CNC = (
    '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" '
    'stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="8"/><circle cx="12" cy="12" r="2"/>'
    '<line x1="22" y1="12" x2="18" y2="12"/><line x1="6" y1="12" x2="2" y2="12"/>'
    '<line x1="12" y1="6" x2="12" y2="2"/><line x1="12" y1="22" x2="12" y2="18"/></svg>'
)
ICO_VIEWPORT = (
    '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" '
    'stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="3" width="18" height="18" rx="2"/>'
    '<path d="M3 9h18"/><path d="M9 21V9"/></svg>'
)
ICO_CPU = (
    '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" '
    'stroke-linecap="round" stroke-linejoin="round"><rect x="4" y="4" width="16" height="16" rx="2"/>'
    '<rect x="9" y="9" width="6" height="6"/><line x1="9" y1="1" x2="9" y2="4"/><line x1="15" y1="1" x2="15" y2="4"/>'
    '<line x1="9" y1="20" x2="9" y2="23"/><line x1="15" y1="20" x2="15" y2="23"/><line x1="20" y1="9" x2="23" y2="9"/>'
    '<line x1="20" y1="14" x2="23" y2="14"/><line x1="1" y1="9" x2="4" y2="9"/><line x1="1" y1="14" x2="4" y2="14"/></svg>'
)
ICO_PULSE = (
    '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" '
    'stroke-linecap="round" stroke-linejoin="round"><polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/></svg>'
)
ICO_CHECK = (
    '<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" '
    'stroke-linecap="round" stroke-linejoin="round"><polyline points="20 6 9 17 4 12"/></svg>'
)

EMPTY_EVIDENCE = f"""<div class="protocol-card">
  <div class="protocol-kicker">VERIFICATION PROTOCOL · 实时核验防线已就绪</div>
  <div class="protocol-list">
    <div class="protocol-item">
      <div class="protocol-dot">{ICO_CHECK}</div>
      <div><div class="protocol-title">原文页码与表行强制绑定</div>
      <div class="protocol-desc">每条数值答案自动核验原厂工艺表与原文片段，点击直达对应 PDF 页码。</div></div>
    </div>
    <div class="protocol-item">
      <div class="protocol-dot">{ICO_CHECK}</div>
      <div><div class="protocol-title">BM25 牌号精确召回 + 跨语言精排</div>
      <div class="protocol-desc">针对 MC6015 / S45C / G41 等工业牌号保留切词，融合 BGE-M3 语义与交叉重排。</div></div>
    </div>
    <div class="protocol-item">
      <div class="protocol-dot">{ICO_CHECK}</div>
      <div><div class="protocol-title">低分早退防幻觉拦截</div>
      <div class="protocol-desc">超出知识库依据或缺少工况条件时自动拒答并指出缺失项，不编造工艺参数。</div></div>
    </div>
  </div>
</div>"""

EMPTY_TRACE = '<p class="evidence-empty">暂无检索记录。提问后将展示分阶段耗时比例条与候选精排置信度。</p>'
EMPTY_PREVIEW = '<p class="evidence-empty">上传文本型 PDF 后点击「解析预览」，先核对正文切片与参数表格抽取效果，再执行增量入库。</p>'
EMPTY_SVG = '<p class="evidence-empty">在左侧选择工况预设模板或自定义毫米级 DXF，点击「校验参数并生成 NC」即可渲染工程刀路仿真与数控参数读数。</p>'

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
    ("G41 刀补方向规范", "Haas 2025铣床手册中，G41刀具半径补偿表示左侧还是右侧补偿？"),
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


def _panel_hd(title, sub="", icon_svg=ICO_CHAT, tone="", badge=""):
    ico_cls = f"panel-ico {tone}".strip()
    sub_html = f'<p class="panel-sub">{html.escape(sub)}</p>' if sub else ""
    badge_html = f'<span class="panel-badge">{html.escape(badge)}</span>' if badge else ""
    return (
        f'<div class="panel-hd"><div class="panel-hd-left">'
        f'<div class="{ico_cls}">{icon_svg}</div>'
        f'<div class="panel-title-grp"><h2 class="panel-title">{html.escape(title)}</h2>{sub_html}</div>'
        f'</div>{badge_html}</div>'
    )


def _render_sidebar_brand():
    return """<div class="sb-brand">
      <div class="sb-logo">
        <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="white" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
          <polygon points="12 2 21 7 21 17 12 22 3 17 3 7 12 2"/>
          <circle cx="12" cy="12" r="3"/>
          <line x1="12" y1="2" x2="12" y2="9"/>
        </svg>
      </div>
      <div class="sb-brand-text">
        <div class="sb-brand-row">
          <span class="sb-wordmark">CraftRAG</span>
          <span class="sb-edition">ENT 2.4</span>
        </div>
        <span class="sb-tagline">精密制造工艺智能引擎</span>
      </div>
    </div>"""


def _render_sidebar_telemetry(summary, model_name):
    total = max(1, summary["total_chunks"])
    tbl_pct = round(summary["table_rows"] / total * 100, 1)
    txt_pct = round(100.0 - tbl_pct, 1)
    beacon_cls = "beacon" if summary["has_dense"] else "beacon warn"
    idx_txt = "双索引在线" if summary["has_dense"] else "BM25 离线"
    snap = summary["snapshot"] or "未建库"
    return f"""<div class="sb-telemetry">
      <div class="sb-tel-head">
        <span class="sb-tel-status"><span class="{beacon_cls}"></span>{idx_txt}</span>
        <span class="sb-tel-badge">READY</span>
      </div>
      <div class="sb-tel-metrics">
        <div class="sb-tel-cell"><span class="sb-tel-num">{len(summary['documents'])}</span><span class="sb-tel-lbl">工艺规程</span></div>
        <div class="sb-tel-cell"><span class="sb-tel-num">{summary['total_pages']}</span><span class="sb-tel-lbl">索引页数</span></div>
        <div class="sb-tel-cell"><span class="sb-tel-num">{summary['total_chunks']}</span><span class="sb-tel-lbl">知识条目</span></div>
      </div>
      <div class="sb-tel-bar" title="表格行 {tbl_pct}% / 正文块 {txt_pct}%">
        <div class="sb-tel-bar-tbl" style="width:{tbl_pct}%"></div>
        <div class="sb-tel-bar-txt" style="width:{txt_pct}%"></div>
      </div>
      <div class="sb-tel-kv"><span>SNAPSHOT</span><strong>{html.escape(snap)}</strong></div>
      <div class="sb-tel-kv"><span>LLM</span><strong>{html.escape(model_name or '未配置')}</strong></div>
    </div>
    <div class="sb-compliance">
      <span>●</span><span>本地可审计 · 零幻觉溯源护栏</span>
    </div>"""


def _render_stage_header(tab_id, summary, model_name):
    group, title, desc = NAV_META.get(tab_id, NAV_META["qa"])
    beacon_cls = "beacon" if summary["has_dense"] else "beacon warn"
    idx_label = "Chroma + BM25" if summary["has_dense"] else "BM25 离线"
    return f"""<header class="stage-header">
      <div class="stage-hd-left">
        <div class="stage-breadcrumb">
          <div class="stage-crumb-path"><span>CraftRAG 企业工艺智库</span><span>/</span><span>{html.escape(group)}</span></div>
          <div class="stage-title-line">
            <h1 class="stage-title">{html.escape(title)}</h1>
            <span class="stage-sub">{html.escape(desc)}</span>
          </div>
        </div>
      </div>
      <div class="stage-hd-right">
        <span class="hd-chip"><span class="{beacon_cls}"></span>{idx_label}</span>
        <span class="hd-chip mono">{len(summary['documents'])} DOCS · {summary['total_chunks']} CHUNKS</span>
        <span class="hd-chip mono brand">{html.escape(model_name or '未配置')}</span>
      </div>
    </header>"""


def _format_evidence_body(text: str, is_table: bool) -> str:
    """Format pipe-delimited table rows as an engineered 2-column tooling datasheet."""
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
        v_cls = "kv-v num-spec" if _NUM_SPEC_RE.match(v) or any(t in k.lower() for t in ("vc", "f (", "ap", "硬度", "进给", "速度", "深度")) else "kv-v"
        items.append(f'<div class="kv-item"><span class="kv-k">{html.escape(k)}</span><span class="{v_cls}">{html.escape(v)}</span></div>')
    head = f'<div class="kv-title">{html.escape(title)}</div>' if title else ""
    return f'<div class="kv-card">{head}<div class="kv-grid">{"".join(items)}</div></div>'


def _render_kb_kpis(summary):
    total = max(1, summary["total_chunks"])
    tbl_ratio = round(summary["table_rows"] / total * 100, 1)
    idx_mode = "Chroma 1024d + BM25" if summary["has_dense"] else "仅 BM25 稀疏"
    return f"""<div class="kpi-grid">
      <div class="kpi-box">
        <div class="kpi-top"><span class="kpi-label">已入库工艺规程</span><span class="kpi-ico c1">{ICO_DB}</span></div>
        <div class="kpi-val-row"><span class="kpi-value">{len(summary['documents'])}</span><span class="kpi-unit">份</span></div>
        <div class="kpi-sub"><span>快照 {html.escape(summary['snapshot'] or '未建库')}</span></div>
      </div>
      <div class="kpi-box">
        <div class="kpi-top"><span class="kpi-label">覆盖原文档页数</span><span class="kpi-ico c2">{ICO_VIEWPORT}</span></div>
        <div class="kpi-val-row"><span class="kpi-value">{summary['total_pages']}</span><span class="kpi-unit">页</span></div>
        <div class="kpi-sub"><span>页码级坐标锚定</span></div>
      </div>
      <div class="kpi-box">
        <div class="kpi-top"><span class="kpi-label">正文语义切片</span><span class="kpi-ico c3">{ICO_CHAT}</span></div>
        <div class="kpi-val-row"><span class="kpi-value">{summary['text_chunks']}</span><span class="kpi-unit">块</span></div>
        <div class="kpi-sub"><span>500 字滑窗 · 75 字重叠</span></div>
      </div>
      <div class="kpi-box">
        <div class="kpi-top"><span class="kpi-label">结构化参数表行</span><span class="kpi-ico c4">{ICO_SHIELD}</span></div>
        <div class="kpi-val-row"><span class="kpi-value">{summary['table_rows']}</span><span class="kpi-unit">行</span></div>
        <div class="kpi-sub"><span>{idx_mode}</span><span>占比 {tbl_ratio}%</span></div>
      </div>
    </div>"""


def _render_kb_table(summary):
    if not summary["documents"]:
        return '<p class="evidence-empty">当前知识库为空，请在右侧上传工艺 PDF 执行入库。</p>'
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
            f"<span class='page-range' title='覆盖页码：{html.escape(pg_str)}'>p.{html.escape(pg_str)}</span></div></td>"
            f"<td class='nowrap'><span class='comp-bar' title='表格行 {doc['table_rows']} / 正文 {doc['text_chunks']}'>"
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
            f'<strong>低分早退拦截已触发：</strong>最高精排分 {trace.get("top_score")} &lt; 阈值 {trace.get("threshold")}，已跳过生成直接拒答。</div>'
        )
    latency_html = f"""<div class="latency-box">
      <div class="latency-top">
        <span style="font-size:12px;font-weight:600;color:#334155">{html.escape(str(mode_name))} · {html.escape(str(result.get("method", "llm")).upper())}</span>
        <span class="latency-total">总耗时 {sec.get("total", 0):.2f}s</span>
      </div>
      <div class="latency-track">
        <div class="lat-seg-rw" style="width:{p_rw}%"></div>
        <div class="lat-seg-rt" style="width:{p_rt}%"></div>
        <div class="lat-seg-gn" style="width:{p_gn}%"></div>
      </div>
      <div class="latency-legend">
        <span><i class="leg-dot" style="background:#64748b"></i>改写 {t_rw:.2f}s</span>
        <span><i class="leg-dot" style="background:#2563eb"></i>检索 {t_rt:.2f}s</span>
        <span><i class="leg-dot" style="background:#059669"></i>生成 {t_gn:.2f}s</span>
      </div>
    </div>"""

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
            "<th>#</th><th>来源与页码</th><th class='num'>召回</th><th class='num'>精排 (RRF)</th>"
            "</tr></thead><tbody>" + "".join(rows) + "</tbody></table></div></div>"
        )
    return gate_html + latency_html + rewritten_html + table


def _render_health_matrix(cfg_dict, statuses=None):
    items = statuses or [
        ("向量嵌入引擎", cfg_dict.get("EMBED_MODEL", "BAAI/bge-m3"), "idle", "待检测", "查询向量与本地 Chroma 索引保持 1024 维一致"),
        ("交叉重排引擎", cfg_dict.get("RERANK_MODEL", "BAAI/bge-reranker-v2-m3"), "idle", "待检测", "对 BM25 + 向量融合候选执行语义精排与低分早退"),
        ("工艺生成引擎", cfg_dict.get("USTC_MODEL", "qwen3.8-flash-next"), "idle", "待检测", "兼容 OpenAI Chat Completions 与严格 JSON 契约输出"),
    ]
    tiles = []
    for name, model_id, state, badge, msg in items:
        tiles.append(
            f'<div class="health-tile {state}">'
            f'<div class="health-head"><span class="health-name">{html.escape(name)}</span>'
            f'<span class="health-pill">{html.escape(badge)}</span></div>'
            f'<div class="health-model" title="{html.escape(model_id)}">{html.escape(model_id)}</div>'
            f'<div class="health-msg">{html.escape(msg)}</div></div>'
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
            else '<div class="pdf-link-row" style="font-size:11.5px;color:#64748b">（本地未附同名 PDF 原件）</div>'
        )
        body_html = _format_evidence_body(ref["text"], is_tbl)
        sources.append(
            f'<details open><summary><span class="ref-badge">{int(key):02d}</span>'
            f'<span>{html.escape(name)} · 第 {page} 页</span>{loc_tag}</summary>'
            f"{link}{body_html}</details>"
        )
    turns = (history + [{"问题": result["standalone"], "答案": text}])[-3:]
    messages = list(messages or []) + [{"role": "user", "content": question}, {"role": "assistant", "content": text}]
    ev_html = "".join(sources) or '<p class="evidence-empty">本次回复未引用具体手册条目（已触发缺口提示或低分安全拦截）。</p>'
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
        _render_stage_header(active_tab or "kb", summary, model_name),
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
        f'提取 <strong>{n_text}</strong> 个正文切片、<strong>{n_rows}</strong> 个结构化参数表行（尚未写库）。</div>'
        + warn_html
    )
    sample_cards = []
    for idx, c in enumerate(chunks[:6], 1):
        is_tbl = c["kind"] == "table_row"
        tag = "参数表行" if is_tbl else "正文切片"
        body = _format_evidence_body(c["text"][:320], is_tbl)
        sample_cards.append(
            f'<details{" open" if idx == 1 else ""}><summary><span class="ref-badge">{idx:02d}</span>'
            f'<span>第 {c["page"]} 页 · {html.escape(c["section"])}</span>'
            f'<span class="loc-badge">{tag}</span></summary>{body}</details>'
        )
    if len(chunks) > 6:
        sample_cards.append(f'<p style="font-size:12px;color:#64748b;margin:4px 0 0">仅预览前 6 条，共 {len(chunks)} 条待入库。</p>')
    return notice, '<div id="evidence">' + ("".join(sample_cards) or EMPTY_PREVIEW) + "</div>"


def handle_ingest_pdf(pdf_file, page_spec, bm25_only, active_tab, settings=None):
    if not pdf_file:
        notice = '<div role="alert" class="query-notice">请先选择一份文本型工艺 PDF 文件。</div>'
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
    mode_desc = "BM25 稀疏索引" if bm25_only else "Chroma + BM25 双索引"
    notice = (
        f'<div class="info-notice">增量入库成功（{mode_desc}）：新增 <strong>{info["added_pages"]}</strong> 页 / '
        f'<strong>{info["added_chunks"]}</strong> 条目，当前总条目 <strong>{info["total_chunks"]}</strong>'
        f'（快照 {html.escape(info["snapshot"])}）。</div>'
    )
    sb_tel, stg_hd, kpis, table, dropdown = refresh_kb(active_tab, settings)
    return notice, sb_tel, stg_hd, kpis, table, dropdown


def handle_remove_doc(source_name, active_tab, settings=None):
    if not source_name:
        return '<div role="alert" class="query-notice">请选择要移除的规程文档。</div>', gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip()
    try:
        info = remove_source(source_name)
    except Exception as exc:
        return f'<div role="alert" class="query-notice">{html.escape(str(exc))}</div>', gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip()
    notice = (
        f'<div class="info-notice">已移除 <strong>{html.escape(source_name)}</strong>（减少 {info["removed_chunks"]} 条，'
        f'剩余 {info["total_chunks"]} 条，复用其余向量零额外嵌入开销）。</div>'
    )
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
        <div class="dro-k"><span>SPINDLE</span><span class="dro-ok">G97</span></div>
        <div class="dro-v">{setup_obj.rpm}<span>rpm</span></div>
        <div class="dro-ref">粗 {n_rough} / 精 {n_fin} 刀</div>
      </div>
      <div class="dro-cell">
        <div class="dro-k"><span>SPEED vc</span><span class="dro-ok">PASS</span></div>
        <div class="dro-v">{vc_span}<span>m/min</span></div>
        <div class="dro-ref">规范 {lim_vc}</div>
      </div>
      <div class="dro-cell">
        <div class="dro-k"><span>FEED f</span><span class="dro-ok">PASS</span></div>
        <div class="dro-v">{setup_obj.feed_mm_rev:g}<span>mm/r</span></div>
        <div class="dro-ref">规范 {lim_f}</div>
      </div>
      <div class="dro-cell">
        <div class="dro-k"><span>MAX ap</span><span class="dro-ok">PASS</span></div>
        <div class="dro-v">{max_ap:g}<span>mm</span></div>
        <div class="dro-ref">规范 {lim_ap}</div>
      </div>
    </div>
    <div class="info-notice" style="margin-top:10px">
      <strong>原厂切削规范核验通过</strong> · 依据 {html.escape(card_data["source"])} 第 {card_data["page"]} 页 · 表 {html.escape(str(card_data["table"]))} 第 {card_data["row"]} 行（理想刀尖二维外径与防穿料回放通过）
    </div>"""
    return (
        svg_html,
        dro_html,
        gr.update(value=nc_text, visible=True),
        gr.update(value=str(path / "O0701.nc"), visible=True),
        gr.update(value=str(path / "工序卡.json"), visible=True),
    )


def apply_settings(active_tab, previous, *fields):
    try:
        values = select_settings(config(), previous, *fields)
    except ValueError as exc:
        raise gr.Error(str(exc)) from None
    summary = library_summary()
    merged = {**config(), **values}
    notice = (
        f'<div class="info-notice">会话配置已立即生效：生成模型 <strong>{html.escape(values["USTC_MODEL"])}</strong>，'
        f'重排序模型 <strong>{html.escape(values["RERANK_MODEL"])}</strong>。</div>'
    )
    return (
        values,
        "",
        "",
        notice,
        _render_health_matrix(merged),
        _render_sidebar_telemetry(summary, values["USTC_MODEL"]),
        _render_stage_header(active_tab or "cfg", summary, values["USTC_MODEL"]),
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
            ("向量嵌入引擎", merged.get("EMBED_MODEL", ""), lambda: vectors(client, config(), ["连接测试"])),
            ("交叉重排引擎", merged.get("RERANK_MODEL", ""), lambda: rerank("车削", [{"source": "测试", "page": 1, "text": "车削工序"}], 1)),
            ("工艺生成引擎", merged.get("USTC_MODEL", ""), lambda: model_chat([{"role": "user", "content": "Return a JSON object with the key ok."}])),
        ]
        for name, model_id, fn in checks:
            t0 = time.perf_counter()
            try:
                if not fn():
                    raise ValueError("空响应")
                dt = time.perf_counter() - t0
                statuses.append((name, model_id, "ok", f"正常 · {dt:.2f}s", "握手与响应格式验证通过，可投入生产检索与生成。"))
            except Exception as exc:
                statuses.append((name, model_id, "err", "连接异常", explain(exc)))
    ok_n = sum(1 for s in statuses if s[2] == "ok")
    banner = (
        '<div class="info-notice">全部 3 项核心服务连通性检测通过，当前会话配置可正常工作。</div>'
        if ok_n == 3
        else f'<div class="query-notice">连通性检测完成：{ok_n}/3 项正常，请检查异常项的 API 地址、模型名或密钥。</div>'
    )
    return banner, _render_health_matrix(merged, statuses)


def switch_view(target_id, settings=None):
    summary = library_summary()
    with use_settings(settings):
        model_name = config().get("USTC_MODEL", "")

    def _cls(key, icon_cls):
        return ["nav-btn", icon_cls, "nav-active"] if key == target_id else ["nav-btn", icon_cls]

    return (
        target_id,
        gr.update(selected=target_id),
        _render_stage_header(target_id, summary, model_name),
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

    with gr.Blocks(title="CraftRAG · 企业级精密制造工艺智库", analytics_enabled=False) as ui:
        settings = gr.State({})
        active_tab = gr.State("qa")

        with gr.Row(elem_id="app-shell"):
            # ==================== LEFT VERTICAL NAVIGATION SIDEBAR ====================
            with gr.Column(elem_id="sidebar", scale=0, min_width=256):
                gr.HTML(_render_sidebar_brand())
                gr.HTML('<div class="sb-group-label">WORKSPACE · 智能工作台</div>')
                nav_qa = gr.Button("工艺检索与问答", elem_classes=["nav-btn", "nav-qa", "nav-active"])
                nav_nc = gr.Button("数控工艺与编程", elem_classes=["nav-btn", "nav-nc"])
                gr.HTML('<div class="sb-group-label">OPERATIONS · 资产与运维</div>')
                nav_kb = gr.Button("工艺知识库", elem_classes=["nav-btn", "nav-kb"])
                nav_cfg = gr.Button("系统与模型配置", elem_classes=["nav-btn", "nav-cfg"])
                gr.HTML('<div class="sb-spacer"></div>')
                sb_telemetry = gr.HTML(_render_sidebar_telemetry(init_summary, init_model))

            # ==================== RIGHT FLUID ENTERPRISE WORKSPACE ====================
            with gr.Column(elem_id="main-stage", scale=1):
                stage_header = gr.HTML(_render_stage_header("qa", init_summary, init_model))

                with gr.Tabs(elem_id="workspace-tabs", selected="qa") as tabs:
                    # ---------- VIEW 1: 工艺检索与问答 ----------
                    with gr.Tab("工艺检索与问答", id="qa"):
                        state = gr.State([])
                        last_result = gr.State(None)
                        with gr.Row(elem_classes="bench-row"):
                            with gr.Column(scale=13, elem_classes="work-card"):
                                gr.HTML(_panel_hd("工艺问答工作区", "支持连续追问与多策略实时切换", ICO_CHAT, badge="ZERO-HALLUCINATION"))
                                with gr.Row(elem_classes="qa-toolbar"):
                                    mode = gr.Dropdown(
                                        choices=MODE_CHOICES,
                                        value="rerank",
                                        label="检索策略",
                                        scale=3,
                                        min_width=180,
                                    )
                                    export_btn = gr.Button("导出报告", scale=0, min_width=94)
                                    clear = gr.Button("新会话", scale=0, min_width=76)
                                chat = gr.Chatbot(
                                    show_label=False,
                                    height=330,
                                    buttons=["copy"],
                                    elem_classes="chat-stream",
                                    placeholder="输入机械加工参数、机床分配、刀片选型或 CNC 指令问题；支持多轮追问。",
                                )
                                with gr.Row(elem_classes="qa-composer"):
                                    q = gr.Textbox(
                                        show_label=False,
                                        placeholder="输入工艺问题或追问，按 Enter 立即检索核验…",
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
                                gr.HTML('<div class="scenario-label">QUICK SCENARIOS · 典型工艺验证场景</div>')
                                with gr.Row(elem_classes="prompt-bar"):
                                    for label, prompt_text in QUICK_PROMPTS:
                                        chip = gr.Button(label, size="sm", elem_classes="prompt-chip", scale=1)
                                        chip.click(lambda t=prompt_text: t, outputs=[q], api_name=False)

                            with gr.Column(scale=8, elem_classes="work-card"):
                                gr.HTML(_panel_hd("引用溯源与核验", "参数规范卡片与原 PDF 页码锚点", ICO_SHIELD, tone="emerald", badge="AUDITED"))
                                evidence = gr.HTML(EMPTY_EVIDENCE, elem_id="evidence")
                                with gr.Accordion("检索追踪与分阶段耗时", open=False, elem_classes="clean-accordion"):
                                    trace_html = gr.HTML(EMPTY_TRACE)
                                with gr.Accordion("结构化工艺 JSON 契约", open=False, elem_classes="clean-accordion"):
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

                    # ---------- VIEW 2: 数控工艺与编程 ----------
                    with gr.Tab("数控工艺与编程", id="nc"):
                        with gr.Row(elem_classes="bench-row"):
                            with gr.Column(scale=9, elem_classes="work-card"):
                                gr.HTML(_panel_hd("轮廓图纸与工况参数", "核对原厂切削表并校验参数范围", ICO_CNC, badge="HAAS 2-AXIS"))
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
                                    '<div class="boundary-callout">'
                                    "<strong>工艺适用边界：</strong>Haas 两轴毫米外圆车削（G54 端面零点 · T0101 · 直径编程），"
                                    "内置防穿料、防超切深与卡爪安全界校验；上机前须经目标控制器仿真复核。</div>"
                                )

                            with gr.Column(scale=13, elem_classes="work-card"):
                                gr.HTML(_panel_hd("CAD 二维刀路仿真与程序交付", "粗车 / 精车 / 快移轨迹与实时参数读数", ICO_VIEWPORT, tone="slate", badge="XZ REPLAY"))
                                svg_view = gr.HTML(EMPTY_SVG)
                                nc_evidence = gr.HTML()
                                nc_code_view = gr.Code(
                                    label="数控程序预览（O0701.nc · 支持一键复制）",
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

                    # ---------- VIEW 3: 工艺知识库 ----------
                    with gr.Tab("工艺知识库", id="kb"):
                        kb_kpis = gr.HTML(_render_kb_kpis(init_summary))
                        with gr.Row(elem_classes="bench-row"):
                            with gr.Column(scale=13, elem_classes="work-card"):
                                with gr.Row(elem_classes="panel-hd-row"):
                                    gr.HTML(_panel_hd("已入库工艺规程资产清单", "蓝条为结构化参数表行，绿条为正文语义切片", ICO_DB))
                                    kb_refresh = gr.Button("刷新索引", size="sm", scale=0, min_width=88)
                                kb_table = gr.HTML(_render_kb_table(init_summary))
                                with gr.Accordion("文档移除与版本维护（复用其余向量 · 零额外嵌入开销）", open=False, elem_classes="clean-accordion"):
                                    with gr.Row(elem_classes="qa-toolbar"):
                                        remove_dropdown = gr.Dropdown(
                                            choices=init_docs,
                                            value=init_docs[0] if init_docs else None,
                                            label="选择需移除的规程文档",
                                            scale=3,
                                        )
                                        remove_btn = gr.Button("移除文档", scale=1)

                            with gr.Column(scale=8, elem_classes="work-card"):
                                gr.HTML(_panel_hd("文档导入与增量建库", "支持文本型 PDF 解析预览与按页入库", ICO_UPLOAD, tone="slate", badge="INCREMENTAL"))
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
                                    preview_btn = gr.Button("① 解析预览", scale=1)
                                    ingest_btn = gr.Button("② 增量入库", variant="primary", scale=1)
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
                                gr.HTML(_panel_hd("大语言模型服务（LLM）", "兼容 OpenAI 接口与严格 JSON 契约输出", ICO_CPU, badge="GENERATION"))
                                base = gr.Textbox(label="API 基础地址", value=defaults.get("USTC_API_BASE"))
                                model = gr.Textbox(label="模型名称", value=defaults.get("USTC_MODEL"))
                                key = gr.Textbox(
                                    label="API Key",
                                    type="password",
                                    placeholder="留空沿用同地址已存密钥",
                                )
                                gr.HTML('<div class="scenario-label">QUICK PRESETS · 快速填充已验证模型</div>')
                                with gr.Row(elem_classes="prompt-bar cols-3"):
                                    preset_ustc_qwen = gr.Button("qwen3.8-flash-next", size="sm", elem_classes="prompt-chip", scale=1)
                                    preset_ustc_glm = gr.Button("glm-5.3-flash", size="sm", elem_classes="prompt-chip", scale=1)
                                    preset_sf = gr.Button("Qwen2.5-7B", size="sm", elem_classes="prompt-chip", scale=1)

                            with gr.Column(elem_classes="work-card"):
                                gr.HTML(_panel_hd("向量嵌入与精排引擎", "Embedding 模型须与本地 Chroma 快照保持一致", ICO_DB, tone="slate", badge="RETRIEVAL"))
                                search_base = gr.Textbox(
                                    label="向量与重排序 API 地址", value=defaults.get("SILICONFLOW_API_BASE")
                                )
                                gr.Textbox(
                                    label="向量模型（只读锁定）",
                                    value=defaults.get("EMBED_MODEL"),
                                    interactive=False,
                                )
                                ranker = gr.Textbox(label="交叉重排序模型", value=defaults.get("RERANK_MODEL"))
                                search_key = gr.Textbox(
                                    label="API Key",
                                    type="password",
                                    placeholder="留空沿用同地址已存密钥",
                                )

                        with gr.Column(elem_classes="work-card"):
                            with gr.Row(elem_classes="panel-hd-row"):
                                gr.HTML(_panel_hd("引擎连通性实时诊断", "逐项握手验证 Embedding、Reranker 与 LLM 响应延迟", ICO_PULSE, tone="emerald"))
                                test = gr.Button("测试接口连通性", scale=0, min_width=136)
                                apply = gr.Button("应用到当前会话", variant="primary", scale=0, min_width=136)
                            cfg_notice = gr.HTML()
                            health_matrix = gr.HTML(_render_health_matrix(defaults))

                        ustc_default_base = "https://api.llm.ustc.edu.cn/v1"
                        preset_ustc_qwen.click(
                            lambda: (ustc_default_base, "qwen3.8-flash-next", "", '<div class="info-notice">已填充中科大 <strong>qwen3.8-flash-next</strong>，点击右上角「应用到当前会话」生效。</div>'),
                            outputs=[base, model, key, cfg_notice],
                            api_name=False,
                        )
                        preset_ustc_glm.click(
                            lambda: (ustc_default_base, "glm-5.3-flash", "", '<div class="info-notice">已填充中科大 <strong>glm-5.3-flash</strong>，点击右上角「应用到当前会话」生效。</div>'),
                            outputs=[base, model, key, cfg_notice],
                            api_name=False,
                        )
                        preset_sf.click(
                            lambda: (
                                defaults.get("SILICONFLOW_API_BASE", "https://api.siliconflow.cn/v1"),
                                "Qwen/Qwen2.5-7B-Instruct",
                                "",
                                '<div class="info-notice">已填充硅基流动备用模型 <strong>Qwen/Qwen2.5-7B-Instruct</strong>，点击右上角「应用到当前会话」生效。</div>',
                            ),
                            outputs=[base, model, key, cfg_notice],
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
        body_background_fill="#eef1f6",
        block_background_fill="#ffffff",
        block_border_color="#e4e9f0",
        block_shadow="none",
        input_background_fill="#ffffff",
        input_border_color="#cbd5e1",
        input_border_width="1px",
        button_primary_background_fill="#0f172a",
        button_primary_background_fill_hover="#1d4ed8",
        button_primary_text_color="#ffffff",
        button_secondary_background_fill="#ffffff",
        button_secondary_border_color="#cbd5e1",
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
