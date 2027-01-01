"""Postprocessor for an explicitly specified teaching cell, using diameter X and metric G54."""
import math
import re
from pathlib import Path

import ezdxf
from pydantic import BaseModel, ConfigDict, Field
from typing import Literal

from search import search
from src.retrieval.store import DEFAULT_INDEX


class Setup(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    profile: Literal["Haas-XZ-demo-v1"]
    material: Literal["S45C"]
    hardness_hb: float = Field(ge=180,le=280)
    tool: Literal["MC6015 FP"]
    operation: Literal["负角外圆一般精加工"]
    stock_diameter_mm: float = Field(gt=0,le=80)
    free_length_mm: float = Field(gt=3,le=150)
    rpm: int = Field(gt=0,le=3500)
    feed_mm_rev: float = Field(gt=0,le=1)


def contour(path):
    if Path(path).stat().st_size > 8_000_000:
        raise ValueError("DXF 超过样件输入限制")
    doc = ezdxf.readfile(path)
    entities = list(doc.modelspace())
    if doc.units != 4 or len(entities)!=1 or entities[0].dxftype()!="LWPOLYLINE":
        raise ValueError("需要毫米 DXF，模型空间仅含一条 TURN_PROFILE 开放轮廓")
    line = entities[0]
    if (line.dxf.layer!="TURN_PROFILE" or line.closed or line.dxf.elevation or
            tuple(line.dxf.extrusion)!=(0,0,1) or line.dxf.const_width):
        raise ValueError("轮廓层、平面或宽度不符合约定")
    points=[]
    for z,r,w1,w2,bulge in line.get_points("xyseb"):
        if (bulge or w1 or w2 or not math.isfinite(z) or not math.isfinite(r)
                or r<=0 or round(z,3)!=z or round(2*r,3)!=2*r):
            raise ValueError("只支持直线、正半径及 0.001 mm 输出精度")
        points.append((float(z),float(2*r)))
    if not 2<=len(points)<=100 or points[0][0]!=0 or len(points)%2:
        raise ValueError("轮廓须从端面开始，逐段交替给出外圆及轴肩")
    sections=[]
    for i in range(0,len(points),2):
        (z,d),(end,other)=points[i:i+2]
        if d!=other or end>=z or (i and (z!=points[i-1][0] or d<=points[i-1][1])):
            raise ValueError("轮廓只支持由端面向卡盘方向直径递增的同轴外圆")
        sections.append((end,d))
    return sections


def conditions(hits):
    # All conditions must occur in fields of ONE table row.
    for h in hits:
        t=h["text"]
        if h["kind"]!="table_row" or not all(k in t for k in (
                "负角刀片","S45C","硬度: HB180─280","切削范围: 精加工","切削范围: 一般切削",
                "刀片材料: MC6015 |","断屑槽: FP |")):
            continue
        limits=[]
        for field in ("切削速度 vc (m/min)", "每转进给量 f (mm/rev)", "切削深度 ap"):
            m=re.search(re.escape(field)+r": (\d+(?:\.\d+)?)\s*[─～–-]\s*(\d+(?:\.\d+)?)",t)
            if not m: break
            limits.append(tuple(map(float,m.groups())))
        if len(limits)==3:
            return h,limits
    raise ValueError("缺少与材料、刀具、工况完全匹配的带单位参数行")


def plan(sections, setup, limits):
    speed,feed,depth=limits
    stock=setup.stock_diameter_mm
    if -sections[-1][0]+3>setup.free_length_mm:
        raise ValueError("轴向行程侵入预留的卡爪空间")
    if not feed[0]<=setup.feed_mm_rev<=feed[1]:
        raise ValueError("进给超出检索到的适用范围")
    passes=[]
    for end,d in reversed(sections):
        ap=round((stock-d)/2,6)
        if not depth[0]<=ap<=depth[1]:
            raise ValueError("单道精车余量超出适用切深，需要另编毛坯或粗加工工序")
        for diameter in (d,stock):
            if not speed[0]<=math.pi*diameter*setup.rpm/1000<=speed[1]:
                raise ValueError("固定转速对应的线速度超出选定工况")
        passes.append((d,end))
        stock=d
    return passes


def postprocess(passes, setup):
    clear=setup.stock_diameter_mm+4
    lines=["%","O0701","(HAAS XZ TEACHING CELL - REVIEW SETUP)",
           "G18 G21 G40 G80 G99","G54","T0101",f"G97 S{setup.rpm} M03","M08",
           f"G00 X{clear:.3f}","G00 Z2.000"]
    for d,end in passes:
        lines += [f"G00 X{d:.3f}",f"G01 Z{end:.3f} F{setup.feed_mm_rev:.4f}",
                  "G01 Z2.000",f"G00 X{clear:.3f}"]
    return "\n".join(lines+["M09","M05","M30","%",""])


def verify(code, sections, setup):
    """Replay the emitted axis words against a piecewise cylindrical stock model."""
    ends=[0]+[z for z,d in sections]
    stock=[setup.stock_diameter_mm]*len(sections)
    x,z=setup.stock_diameter_mm+4,2.0
    for line in code.splitlines():
        if not line.startswith(("G01 ","G00 ")): continue
        motion,axis,*rest=line.split()
        target=float(axis[1:])
        if axis[0]=="X":
            if z<=0: raise ValueError("在工件内部执行径向定位")
            x=target
        elif axis[0]=="Z":
            if target < -setup.free_length_mm+3: raise ValueError("轴向越界")
            for i,(a,b) in enumerate(zip(ends,ends[1:])):
                overlap=min(max(z,target),a)-max(min(z,target),b)
                if overlap<=0 or x>=stock[i]: continue
                if motion=="G00": raise ValueError("快速定位穿过毛坯")
                if overlap<a-b-1e-6: raise ValueError("走刀未覆盖完整轴段")
                stock[i]=x
            z=target
        else:
            raise ValueError("不支持的运动轴")
    if any(abs(actual-expected)>0.0005 for actual,(_,expected) in zip(stock,sections)):
        raise ValueError("回放所得外径不符图纸")
    return stock


def render_toolpath_svg(sections, setup, passes):
    """Render an interactive-quality 2D X/Z shaft contour and G00/G01 toolpath SVG."""
    w, h = 640, 270
    pad_l, pad_r, pad_t, pad_b = 58, 48, 34, 42
    z_min = -setup.free_length_mm
    z_max = 6.0
    r_max = (setup.stock_diameter_mm + 8.0) / 2.0

    def sx(z):
        return pad_l + (z - z_min) / (z_max - z_min) * (w - pad_l - pad_r)

    cy = pad_t + (h - pad_t - pad_b) / 2.0
    scale_r = (h - pad_t - pad_b) / (2.0 * r_max)

    def sy_top(r):
        return cy - r * scale_r

    def sy_bot(r):
        return cy + r * scale_r

    stock_r = setup.stock_diameter_mm / 2.0
    clear_r = (setup.stock_diameter_mm + 4.0) / 2.0
    jaw_z = -(setup.free_length_mm - 3.0)

    # Finished outer contour (top half and mirrored bottom half)
    top_pts = [(0.0, sections[0][1] / 2.0)]
    for i, (end_z, d) in enumerate(sections):
        r = d / 2.0
        top_pts.append((end_z, r))
        if i + 1 < len(sections):
            top_pts.append((end_z, sections[i + 1][1] / 2.0))
    last_z = sections[-1][0]
    top_pts.append((last_z, stock_r))
    top_pts.append((z_min, stock_r))
    poly_pts = (
        [(sx(z), sy_top(r)) for z, r in top_pts]
        + [(sx(z), sy_bot(r)) for z, r in reversed(top_pts)]
    )
    poly_str = " ".join(f"{x:.1f},{y:.1f}" for x, y in poly_pts)

    # Toolpath segments on upper X+ half
    rapid_paths = []
    feed_paths = []
    cur_z, cur_r = 2.0, clear_r
    for d, end_z in passes:
        r = d / 2.0
        rapid_paths.append((cur_z, cur_r, 2.0, r))
        feed_paths.append((2.0, r, end_z, r))
        feed_paths.append((end_z, r, 2.0, r))
        rapid_paths.append((2.0, r, 2.0, clear_r))
        cur_z, cur_r = 2.0, clear_r

    parts = [
        f'<svg viewBox="0 0 {w} {h}" width="100%" xmlns="http://www.w3.org/2000/svg" '
        f'style="background:#fbfdfc;border:1px solid #d4ded9;border-radius:10px;display:block">',
        # Chuck safety zone
        f'<rect x="{sx(z_min):.1f}" y="{pad_t}" width="{max(2.0, sx(jaw_z)-sx(z_min)):.1f}" '
        f'height="{h-pad_t-pad_b}" fill="#fee2e2" opacity="0.65"/>',
        f'<line x1="{sx(jaw_z):.1f}" y1="{pad_t}" x2="{sx(jaw_z):.1f}" y2="{h-pad_b}" '
        f'stroke="#dc2626" stroke-width="1.2" stroke-dasharray="4 3"/>',
        # Raw stock silhouette
        f'<rect x="{sx(z_min):.1f}" y="{sy_top(stock_r):.1f}" '
        f'width="{sx(0)-sx(z_min):.1f}" height="{sy_bot(stock_r)-sy_top(stock_r):.1f}" '
        f'fill="#e2e8f0" fill-opacity="0.38" stroke="#64748b" stroke-width="1.2" stroke-dasharray="5 3"/>',
        # Finished shaft profile
        f'<polygon points="{poly_str}" fill="#17675e" fill-opacity="0.22" stroke="#115e59" stroke-width="2"/>',
        # Z centerline & Z0 datum
        f'<line x1="{pad_l-14}" y1="{cy:.1f}" x2="{w-pad_r+18}" y2="{cy:.1f}" '
        f'stroke="#475569" stroke-width="1" stroke-dasharray="8 4 2 4"/>',
        f'<line x1="{sx(0):.1f}" y1="{pad_t-4}" x2="{sx(0):.1f}" y2="{h-pad_b+4}" '
        f'stroke="#0f172a" stroke-width="1" stroke-dasharray="2 2" opacity="0.5"/>',
    ]
    for z1, r1, z2, r2 in rapid_paths:
        parts.append(
            f'<line x1="{sx(z1):.1f}" y1="{sy_top(r1):.1f}" x2="{sx(z2):.1f}" y2="{sy_top(r2):.1f}" '
            f'stroke="#d97706" stroke-width="1.4" stroke-dasharray="4 3"/>'
        )
    for z1, r1, z2, r2 in feed_paths:
        parts.append(
            f'<line x1="{sx(z1):.1f}" y1="{sy_top(r1):.1f}" x2="{sx(z2):.1f}" y2="{sy_top(r2):.1f}" '
            f'stroke="#059669" stroke-width="2.2"/>'
        )

    # Dimension labels for each stepped section
    prev_z = 0.0
    for end_z, d in sections:
        mid_z = (prev_z + end_z) / 2.0
        parts.append(
            f'<text x="{sx(mid_z):.1f}" y="{sy_bot(d/2.0)+15:.1f}" text-anchor="middle" '
            f'font-size="11" fill="#0f172a" font-family="ui-monospace,monospace">Ø{d:g}</text>'
        )
        parts.append(
            f'<text x="{sx(end_z):.1f}" y="{h-12}" text-anchor="middle" '
            f'font-size="10" fill="#475569" font-family="ui-monospace,monospace">Z{end_z:g}</text>'
        )
        prev_z = end_z

    parts += [
        f'<text x="{sx(0):.1f}" y="{h-12}" text-anchor="middle" font-size="10" fill="#0f172a">Z0</text>',
        f'<text x="{sx(jaw_z)+4:.1f}" y="{pad_t+13}" font-size="10" fill="#b91c1c">卡爪安全界 Z{jaw_z:g}</text>',
        # Legend bar
        f'<text x="{pad_l}" y="19" font-size="11" font-weight="600" fill="#0f172a">'
        f'二维外圆轮廓与刀路回放（毛坯 Ø{setup.stock_diameter_mm:g} · 伸出 {setup.free_length_mm:g} mm · {len(passes)} 刀）</text>',
        f'<line x1="420" y1="15" x2="442" y2="15" stroke="#059669" stroke-width="2.2"/>'
        f'<text x="446" y="19" font-size="10" fill="#334155">G01 切削</text>',
        f'<line x1="504" y1="15" x2="526" y2="15" stroke="#d97706" stroke-width="1.5" stroke-dasharray="4 3"/>'
        f'<text x="530" y="19" font-size="10" fill="#334155">G00 快移</text>',
        "</svg>",
    ]
    return "".join(parts)


def compile_job(path, setup, root=DEFAULT_INDEX, mode="rerank"):
    sections = contour(path)
    query = f"{setup.material} HB{setup.hardness_hb:g} HB180～280 负角外圆一般精加工 MC6015 FP 切削速度 每转进给 切削深度"
    h, limits = conditions(search(query, root, mode, 5)[mode])
    passes = plan(sections, setup, limits)
    nc = postprocess(passes, setup)
    result = verify(nc, sections, setup)
    svg = render_toolpath_svg(sections, setup, passes)
    return nc, dict(
        profile=setup.profile,
        setup=setup.model_dump(),
        source=h["source"],
        page=h["page"],
        table=h["table"],
        row=h["row"],
        evidence=h["text"],
        passes_xz_mm=passes,
        replay_diameters_mm=result,
        svg=svg,
        validation="理想刀尖二维外径回放；需目标控制器仿真和装夹复核",
    )
