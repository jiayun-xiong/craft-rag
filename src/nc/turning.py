"""Multi-condition turning planner, deterministic Haas postprocessor, and 2D SVG toolpath replay."""
import math
import re
from pathlib import Path
from typing import Literal

import ezdxf
from pydantic import BaseModel, ConfigDict, Field

from search import search
from src.retrieval.store import DEFAULT_INDEX


class Setup(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    profile: Literal["Haas-XZ-demo-v1"] = "Haas-XZ-demo-v1"
    material: str = Field(min_length=1, max_length=40)
    hardness_hb: float = Field(gt=0, le=500)
    tool: str = Field(min_length=3, max_length=40)
    operation: str = Field(min_length=2, max_length=40)
    stock_diameter_mm: float = Field(gt=0, le=120)
    free_length_mm: float = Field(gt=3, le=200)
    rpm: int = Field(gt=0, le=5000)
    feed_mm_rev: float = Field(gt=0, le=1.5)
    multi_pass: bool = False
    finish_allowance_mm: float = Field(default=0.0, ge=0, le=1.0)


def contour(path):
    if Path(path).stat().st_size > 8_000_000:
        raise ValueError("DXF 超过样件输入限制")
    doc = ezdxf.readfile(path)
    entities = list(doc.modelspace())
    if doc.units != 4 or len(entities) != 1 or entities[0].dxftype() != "LWPOLYLINE":
        raise ValueError("需要毫米 DXF，模型空间仅含一条 TURN_PROFILE 开放轮廓")
    line = entities[0]
    if (
        line.dxf.layer != "TURN_PROFILE"
        or line.closed
        or line.dxf.elevation
        or tuple(line.dxf.extrusion) != (0, 0, 1)
        or line.dxf.const_width
    ):
        raise ValueError("轮廓层、平面或宽度不符合约定")
    points = []
    for z, r, w1, w2, bulge in line.get_points("xyseb"):
        if (
            bulge
            or w1
            or w2
            or not math.isfinite(z)
            or not math.isfinite(r)
            or r <= 0
            or round(z, 3) != z
            or round(2 * r, 3) != 2 * r
        ):
            raise ValueError("只支持直线、正半径及 0.001 mm 输出精度")
        points.append((float(z), float(2 * r)))
    if not 2 <= len(points) <= 100 or points[0][0] != 0 or len(points) % 2:
        raise ValueError("轮廓须从端面开始，逐段交替给出外圆及轴肩")
    sections = []
    for i in range(0, len(points), 2):
        (z, d), (end, other) = points[i : i + 2]
        if d != other or end >= z or (i and (z != points[i - 1][0] or d <= points[i - 1][1])):
            raise ValueError("轮廓只支持由端面向卡盘方向直径递增的同轴外圆")
        sections.append((end, d))
    return sections


def _parse_setup_spec(setup: Setup | None):
    if setup is None:
        return {
            "angle": "负角刀片",
            "material": "S45C",
            "hardness_hb": 210.0,
            "grade": "MC6015",
            "breaker": "FP",
            "stage": "精加工",
            "stability": "一般切削",
        }
    op = setup.operation
    angle = "7°正角刀片" if "正角" in op else "负角刀片"
    stage = next((s for s in ("精加工", "轻切削", "中切削", "粗加工") if s in op), "精加工")
    stability = "不稳定切削" if "不稳定" in op else "一般切削"
    parts = setup.tool.strip().split()
    grade_match = re.search(r"MC\d{4}", setup.tool, re.I)
    if not grade_match or len(parts) < 2:
        raise ValueError("刀具格式须为“牌号 断屑槽”，例如 MC6015 FP 或 MC6025 LP")
    grade = grade_match.group(0).upper()
    breaker = parts[-1].upper()
    return {
        "angle": angle,
        "material": setup.material.strip(),
        "hardness_hb": float(setup.hardness_hb),
        "grade": grade,
        "breaker": breaker,
        "stage": stage,
        "stability": stability,
    }


def _material_matches(row_text: str, material: str) -> bool:
    mat_up = material.upper()
    if any(k in mat_up for k in ("SS400", "S10C")) or "软钢" in material:
        return "软钢" in row_text
    if "SNCM439" in mat_up:
        return "SNCM439" in row_text
    if any(k in mat_up for k in ("S45C", "SCM440", "45")) or any(k in material for k in ("碳钢", "合金钢")):
        return "碳钢、合金钢" in row_text
    return mat_up in row_text.upper()


def _hardness_matches(row_text: str, hb: float) -> bool:
    m_lt = re.search(r"硬度:\s*<\s*HB(\d+(?:\.\d+)?)", row_text)
    if m_lt:
        return hb < float(m_lt.group(1))
    m_rng = re.search(r"硬度:\s*HB(\d+(?:\.\d+)?)\s*[─～–-]\s*(\d+(?:\.\d+)?)", row_text)
    if m_rng:
        return float(m_rng.group(1)) <= hb <= float(m_rng.group(2))
    return False


def _breaker_matches(row_text: str, breaker: str) -> bool:
    m = re.search(r"断屑槽:\s*([^|]+)", row_text)
    if not m:
        return False
    tokens = [tok.strip().upper() for tok in re.split(r"[,，/\s]+", m.group(1)) if tok.strip()]
    return breaker.upper() in tokens


def conditions(hits, setup: Setup | None = None):
    """Match all requested material/hardness/tool/operation conditions inside ONE handbook table row."""
    spec = _parse_setup_spec(setup)
    for h in hits:
        t = h["text"]
        if h.get("kind") != "table_row":
            continue
        if spec["angle"] not in t:
            continue
        if f"切削范围: {spec['stage']}" not in t or f"切削范围: {spec['stability']}" not in t:
            continue
        if f"刀片材料: {spec['grade']} |" not in t:
            continue
        if not (_material_matches(t, spec["material"]) and _hardness_matches(t, spec["hardness_hb"]) and _breaker_matches(t, spec["breaker"])):
            continue
        limits = []
        for field in ("切削速度 vc (m/min)", "每转进给量 f (mm/rev)", "切削深度 ap"):
            m = re.search(re.escape(field) + r": (\d+(?:\.\d+)?)\s*[─～–-]\s*(\d+(?:\.\d+)?)", t)
            if not m:
                break
            limits.append(tuple(map(float, m.groups())))
        if len(limits) == 3:
            return h, limits
    raise ValueError(
        f"缺少与工况完全匹配的带单位参数行（{spec['angle']} · {spec['material']} HB{spec['hardness_hb']:g} · "
        f"{spec['grade']} {spec['breaker']} · {spec['stage']}/{spec['stability']}）"
    )


def plan_detailed(sections, setup: Setup, limits):
    """Plan single-pass finish or automatic multi-pass roughing + finishing with full parameter verification."""
    speed, feed, depth = limits
    stock = setup.stock_diameter_mm
    if -sections[-1][0] + 3 > setup.free_length_mm:
        raise ValueError("轴向行程侵入预留的卡爪空间")
    if not feed[0] <= setup.feed_mm_rev <= feed[1]:
        raise ValueError(f"进给 {setup.feed_mm_rev} 超出检索到的适用范围 {feed[0]}～{feed[1]} mm/rev")

    detailed = []
    for end, target_d in reversed(sections):
        if target_d >= stock:
            raise ValueError(f"目标外径 Ø{target_d:g} 须小于当前毛坯/上级外径 Ø{stock:g}")
        total_ap = round((stock - target_d) / 2.0, 6)

        if not setup.multi_pass:
            if not depth[0] <= total_ap <= depth[1]:
                raise ValueError(
                    f"单道精车余量 {total_ap:g} mm 超出适用切深 {depth[0]}～{depth[1]} mm，"
                    "可开启 multi_pass 自动分层粗精车或另编粗加工工序"
                )
            step_specs = [(target_d, total_ap, "finish")]
        else:
            fin = round(setup.finish_allowance_mm, 6)
            if total_ap < depth[0]:
                raise ValueError(f"总切深余量 {total_ap:g} mm 小于最小推荐切深 {depth[0]} mm")
            if fin > 0:
                if not depth[0] <= fin <= depth[1]:
                    raise ValueError(f"精车余量 {fin:g} mm 超出适用切深 {depth[0]}～{depth[1]} mm")
                if total_ap <= fin:
                    step_specs = [(target_d, total_ap, "finish")]
                else:
                    rough_total = round(total_ap - fin, 6)
                    n_rough = max(1, math.ceil(rough_total / depth[1]))
                    rough_ap = rough_total / n_rough
                    if rough_ap < depth[0] - 1e-6:
                        raise ValueError(
                            f"分层粗车每刀切深 {rough_ap:.3f} mm 低于手册最小切深 {depth[0]} mm，请调整毛坯或精车余量"
                        )
                    step_specs = []
                    cur = stock
                    for idx in range(1, n_rough + 1):
                        next_d = round(stock - 2.0 * rough_ap * idx, 3)
                        if idx == n_rough:
                            next_d = round(target_d + 2.0 * fin, 3)
                        actual_ap = round((cur - next_d) / 2.0, 6)
                        if not depth[0] - 1e-6 <= actual_ap <= depth[1] + 1e-6:
                            raise ValueError(f"粗车切深 {actual_ap:.3f} mm 超出推荐范围 {depth[0]}～{depth[1]} mm")
                        step_specs.append((next_d, actual_ap, "rough"))
                        cur = next_d
                    final_ap = round((cur - target_d) / 2.0, 6)
                    step_specs.append((target_d, final_ap, "finish"))
            else:
                if total_ap <= depth[1]:
                    step_specs = [(target_d, total_ap, "finish")]
                else:
                    n_passes = math.ceil(total_ap / depth[1])
                    step_ap = total_ap / n_passes
                    if step_ap < depth[0] - 1e-6:
                        raise ValueError(f"等分切深 {step_ap:.3f} mm 低于手册最小切深 {depth[0]} mm")
                    step_specs = []
                    cur = stock
                    for idx in range(1, n_passes + 1):
                        next_d = target_d if idx == n_passes else round(stock - 2.0 * step_ap * idx, 3)
                        actual_ap = round((cur - next_d) / 2.0, 6)
                        if not depth[0] - 1e-6 <= actual_ap <= depth[1] + 1e-6:
                            raise ValueError(f"分层切深 {actual_ap:.3f} mm 超出推荐范围 {depth[0]}～{depth[1]} mm")
                        stage = "finish" if idx == n_passes else "rough"
                        step_specs.append((next_d, actual_ap, stage))
                        cur = next_d

        cur_diam = stock
        for d, ap, stage in step_specs:
            for diameter in (d, cur_diam):
                vc = math.pi * diameter * setup.rpm / 1000.0
                if not speed[0] <= vc <= speed[1]:
                    raise ValueError(
                        f"固定转速 {setup.rpm} rpm 在 Ø{diameter:g} 处线速度 {vc:.1f} m/min "
                        f"超出选定工况 {speed[0]}～{speed[1]} m/min"
                    )
            detailed.append({
                "diameter_mm": d,
                "z_end_mm": end,
                "ap_mm": round(ap, 3),
                "stage": stage,
                "vc_m_min": round(math.pi * d * setup.rpm / 1000.0, 1),
            })
            cur_diam = d
        stock = target_d
    return detailed


def plan(sections, setup: Setup, limits):
    return [(p["diameter_mm"], p["z_end_mm"]) for p in plan_detailed(sections, setup, limits)]


def postprocess(passes, setup: Setup, detailed=None):
    clear = setup.stock_diameter_mm + 4
    lines = [
        "%",
        "O0701",
        f"(HAAS XZ CELL - {setup.material.upper()} {setup.tool.upper()} - REVIEW SETUP)",
        "G18 G21 G40 G80 G99",
        "G54",
        "T0101",
        f"G97 S{setup.rpm} M03",
        "M08",
        f"G00 X{clear:.3f}",
        "G00 Z2.000",
    ]
    for idx, (d, end) in enumerate(passes):
        if detailed and idx < len(detailed):
            info = detailed[idx]
            label = "ROUGH" if info["stage"] == "rough" else "FINISH"
            lines.append(f"({label} PASS {idx + 1}: X{d:.3f} Z{end:.3f} AP={info['ap_mm']:.3f})")
        lines += [
            f"G00 X{d:.3f}",
            f"G01 Z{end:.3f} F{setup.feed_mm_rev:.4f}",
            "G01 Z2.000",
            f"G00 X{clear:.3f}",
        ]
    return "\n".join(lines + ["M09", "M05", "M30", "%", ""])


def verify(code, sections, setup: Setup):
    """Replay the emitted axis words against a piecewise cylindrical stock model."""
    ends = [0] + [z for z, _ in sections]
    stock = [setup.stock_diameter_mm] * len(sections)
    x, z = setup.stock_diameter_mm + 4, 2.0
    for line in code.splitlines():
        if not line.startswith(("G01 ", "G00 ")):
            continue
        motion, axis, *_rest = line.split()
        target = float(axis[1:])
        if axis[0] == "X":
            if z <= 0:
                raise ValueError("在工件内部执行径向定位")
            x = target
        elif axis[0] == "Z":
            if target < -setup.free_length_mm + 3:
                raise ValueError("轴向越界")
            for i, (a, b) in enumerate(zip(ends, ends[1:])):
                overlap = min(max(z, target), a) - max(min(z, target), b)
                if overlap <= 0 or x >= stock[i]:
                    continue
                if motion == "G00":
                    raise ValueError("快速定位穿过毛坯")
                if overlap < a - b - 1e-6:
                    raise ValueError("走刀未覆盖完整轴段")
                stock[i] = x
            z = target
        else:
            raise ValueError("不支持的运动轴")
    if any(abs(actual - expected) > 0.0005 for actual, (_, expected) in zip(stock, sections)):
        raise ValueError("回放所得外径不符图纸")
    return stock


def render_toolpath_svg(sections, setup: Setup, passes, detailed=None):
    """Render 2D X/Z shaft contour and layered roughing/finishing toolpaths as precision CAD SVG."""
    w, h = 680, 310
    hud_h = 36
    pad_l, pad_r, pad_t, pad_b = 58, 48, hud_h + 26, 38
    z_min = -setup.free_length_mm
    z_max = 6.0
    r_max = (setup.stock_diameter_mm + 9.0) / 2.0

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

    top_pts = [(0.0, sections[0][1] / 2.0)]
    for i, (end_z, d) in enumerate(sections):
        r = d / 2.0
        top_pts.append((end_z, r))
        if i + 1 < len(sections):
            top_pts.append((end_z, sections[i + 1][1] / 2.0))
    last_z = sections[-1][0]
    top_pts.append((last_z, stock_r))
    top_pts.append((z_min, stock_r))
    poly_pts = [(sx(z), sy_top(r)) for z, r in top_pts] + [(sx(z), sy_bot(r)) for z, r in reversed(top_pts)]
    poly_str = " ".join(f"{x:.1f},{y:.1f}" for x, y in poly_pts)

    rapid_paths = []
    rough_paths = []
    finish_paths = []
    cur_z, cur_r = 2.0, clear_r
    for idx, (d, end_z) in enumerate(passes):
        stage = detailed[idx]["stage"] if detailed and idx < len(detailed) else "finish"
        r = d / 2.0
        rapid_paths.append((cur_z, cur_r, 2.0, r))
        target_list = rough_paths if stage == "rough" else finish_paths
        target_list.append((2.0, r, end_z, r))
        target_list.append((end_z, r, 2.0, r))
        rapid_paths.append((2.0, r, 2.0, clear_r))
        cur_z, cur_r = 2.0, clear_r

    n_rough = sum(1 for p in (detailed or []) if p["stage"] == "rough")
    n_fin = len(passes) - n_rough
    z0_x = sx(0.0)

    parts = [
        f'<svg viewBox="0 0 {w} {h}" width="100%" xmlns="http://www.w3.org/2000/svg" '
        f'style="background:#fafbfd;border:1px solid #d5dce6;border-radius:10px;display:block;overflow:hidden">',
        "<defs>"
        '<pattern id="cad-minor" width="12" height="12" patternUnits="userSpaceOnUse">'
        '<path d="M 12 0 L 0 0 0 12" fill="none" stroke="#f1f5f9" stroke-width="0.8"/></pattern>'
        '<pattern id="cad-major" width="48" height="48" patternUnits="userSpaceOnUse">'
        '<rect width="48" height="48" fill="url(#cad-minor)"/>'
        '<path d="M 48 0 L 0 0 0 48" fill="none" stroke="#e6ecf3" stroke-width="1"/></pattern>'
        '<pattern id="cad-hatch" width="8" height="8" patternTransform="rotate(45 0 0)" patternUnits="userSpaceOnUse">'
        '<rect width="8" height="8" fill="#eff6ff" fill-opacity="0.72"/>'
        '<line x1="0" y1="0" x2="0" y2="8" stroke="#93c5fd" stroke-width="1.2" stroke-opacity="0.55"/></pattern>'
        '<pattern id="cad-danger" width="7" height="7" patternTransform="rotate(-45 0 0)" patternUnits="userSpaceOnUse">'
        '<rect width="7" height="7" fill="#fef2f2"/>'
        '<line x1="0" y1="0" x2="0" y2="7" stroke="#fca5a5" stroke-width="1.2" stroke-opacity="0.65"/></pattern>'
        "</defs>",
        # Drafting grid background
        f'<rect x="0" y="{hud_h}" width="{w}" height="{h - hud_h}" fill="url(#cad-major)"/>',
        # Top light precision drafting header strip
        f'<rect x="0" y="0" width="{w}" height="{hud_h}" fill="#f4f6fa"/>',
        f'<line x1="0" y1="{hud_h}" x2="{w}" y2="{hud_h}" stroke="#e2e8f0" stroke-width="1"/>',
        '<rect x="14" y="13" width="8" height="8" rx="2" fill="#2563eb"/>',
        f'<text x="29" y="21.5" font-size="11.5" font-weight="600" fill="#0f172a" '
        f'font-family="SF Mono,Menlo,ui-monospace,monospace" letter-spacing="0.02em">'
        f'毛坯 Ø{setup.stock_diameter_mm:g} · 粗车 {n_rough} 刀 / 精车 {n_fin} 刀</text>',
        '<line x1="414" y1="18" x2="432" y2="18" stroke="#2563eb" stroke-width="2"/>'
        '<text x="437" y="21.5" font-size="10.5" fill="#475569">G01 粗车</text>',
        '<line x1="496" y1="18" x2="514" y2="18" stroke="#059669" stroke-width="2.4"/>'
        '<text x="519" y="21.5" font-size="10.5" fill="#475569">G01 精车</text>',
        '<line x1="578" y1="18" x2="596" y2="18" stroke="#d97706" stroke-width="1.5" stroke-dasharray="3 3"/>'
        '<text x="601" y="21.5" font-size="10.5" fill="#475569">G00 快移</text>',
        # Chuck jaw exclusion zone
        f'<rect x="{sx(z_min):.1f}" y="{pad_t - 6}" width="{max(4.0, sx(jaw_z)-sx(z_min)):.1f}" '
        f'height="{h - pad_t - pad_b + 12}" fill="url(#cad-danger)"/>',
        f'<line x1="{sx(jaw_z):.1f}" y1="{pad_t - 6}" x2="{sx(jaw_z):.1f}" y2="{h - pad_b + 6}" '
        f'stroke="#dc2626" stroke-width="1.15" stroke-dasharray="4 3"/>',
        # Raw stock envelope
        f'<rect x="{sx(z_min):.1f}" y="{sy_top(stock_r):.1f}" '
        f'width="{z0_x - sx(z_min):.1f}" height="{sy_bot(stock_r) - sy_top(stock_r):.1f}" '
        f'fill="#e2e8f0" fill-opacity="0.32" stroke="#94a3b8" stroke-width="1.1" stroke-dasharray="4 3"/>',
        # Finished machined contour with 45-deg engineering section hatch
        f'<polygon points="{poly_str}" fill="url(#cad-hatch)" stroke="#0f172a" stroke-width="1.9" stroke-linejoin="round"/>',
        # Spindle centerline (Z axis) & G54 datum (Z0)
        f'<line x1="{pad_l - 18}" y1="{cy:.1f}" x2="{w - pad_r + 22}" y2="{cy:.1f}" '
        f'stroke="#64748b" stroke-width="0.95" stroke-dasharray="10 4 2 4"/>',
        f'<line x1="{z0_x:.1f}" y1="{pad_t - 8}" x2="{z0_x:.1f}" y2="{h - pad_b + 8}" '
        f'stroke="#475569" stroke-width="0.95" stroke-dasharray="3 3" opacity="0.7"/>',
        # G54 Datum target symbol at (0,0)
        f'<circle cx="{z0_x:.1f}" cy="{cy:.1f}" r="4.5" fill="#ffffff" stroke="#0f172a" stroke-width="1.2"/>',
        f'<path d="M {z0_x:.1f} {cy - 4.5:.1f} A 4.5 4.5 0 0 1 {z0_x + 4.5:.1f} {cy:.1f} L {z0_x:.1f} {cy:.1f} Z" fill="#0f172a"/>',
        f'<path d="M {z0_x:.1f} {cy + 4.5:.1f} A 4.5 4.5 0 0 1 {z0_x - 4.5:.1f} {cy:.1f} L {z0_x:.1f} {cy:.1f} Z" fill="#0f172a"/>',
        # Axis markers
        f'<text x="{z0_x + 6:.1f}" y="{pad_t - 1}" font-size="9.5" font-weight="600" fill="#475569" font-family="SF Mono,Menlo,monospace">+X</text>',
        f'<text x="{w - pad_r + 16}" y="{cy - 5:.1f}" font-size="9.5" font-weight="600" fill="#475569" font-family="SF Mono,Menlo,monospace">Z+</text>',
    ]
    for z1, r1, z2, r2 in rapid_paths:
        parts.append(
            f'<line x1="{sx(z1):.1f}" y1="{sy_top(r1):.1f}" x2="{sx(z2):.1f}" y2="{sy_top(r2):.1f}" '
            f'stroke="#d97706" stroke-width="1.25" stroke-dasharray="3 3" opacity="0.88"/>'
        )
    for z1, r1, z2, r2 in rough_paths:
        parts.append(
            f'<line x1="{sx(z1):.1f}" y1="{sy_top(r1):.1f}" x2="{sx(z2):.1f}" y2="{sy_top(r2):.1f}" '
            f'stroke="#2563eb" stroke-width="1.85" opacity="0.9"/>'
        )
    for z1, r1, z2, r2 in finish_paths:
        parts.append(
            f'<line x1="{sx(z1):.1f}" y1="{sy_top(r1):.1f}" x2="{sx(z2):.1f}" y2="{sy_top(r2):.1f}" '
            f'stroke="#059669" stroke-width="2.35"/>'
        )

    prev_z = 0.0
    for end_z, d in sections:
        mid_z = (prev_z + end_z) / 2.0
        parts.append(
            f'<text x="{sx(mid_z):.1f}" y="{sy_bot(d / 2.0) + 16:.1f}" text-anchor="middle" '
            f'font-size="11" font-weight="700" fill="#0f172a" font-family="DIN Alternate,SF Mono,Menlo,monospace">Ø{d:g}</text>'
        )
        parts.append(
            f'<line x1="{sx(end_z):.1f}" y1="{h - pad_b + 3}" x2="{sx(end_z):.1f}" y2="{h - pad_b + 9}" stroke="#94a3b8" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{sx(end_z):.1f}" y="{h - 12}" text-anchor="middle" '
            f'font-size="10" fill="#475569" font-family="SF Mono,Menlo,monospace">Z{end_z:g}</text>'
        )
        prev_z = end_z

    parts += [
        f'<text x="{z0_x:.1f}" y="{h - 12}" text-anchor="middle" font-size="10" font-weight="700" fill="#0f172a" font-family="SF Mono,Menlo,monospace">G54 Z0</text>',
        f'<text x="{sx(jaw_z) + 5:.1f}" y="{pad_t + 8}" font-size="10" font-weight="600" fill="#dc2626">卡爪安全界 Z{jaw_z:g}</text>',
        "</svg>",
    ]
    return "".join(parts)


def compile_job(path, setup: Setup, root=DEFAULT_INDEX, mode="rerank"):
    sections = contour(path)
    spec = _parse_setup_spec(setup)
    hb_tag = "<HB180" if spec["hardness_hb"] < 180 else ("HB180～280" if spec["hardness_hb"] <= 280 else "HB280～350")
    query = (
        f"{spec['angle']} {spec['material']} {hb_tag} {spec['stage']} {spec['stability']} "
        f"{spec['grade']} {spec['breaker']} 切削速度 每转进给 切削深度"
    )
    hits = search(query, root, mode, 12)[mode]
    h, limits = conditions(hits, setup)
    detailed = plan_detailed(sections, setup, limits)
    passes = [(p["diameter_mm"], p["z_end_mm"]) for p in detailed]
    nc = postprocess(passes, setup, detailed)
    result = verify(nc, sections, setup)
    svg = render_toolpath_svg(sections, setup, passes, detailed)
    return nc, dict(
        profile=setup.profile,
        setup=setup.model_dump(),
        source=h["source"],
        page=h["page"],
        table=h["table"],
        row=h["row"],
        evidence=h["text"],
        matched_limits={
            "vc_m_min": list(limits[0]),
            "feed_mm_rev": list(limits[1]),
            "ap_mm": list(limits[2]),
        },
        passes_detail=detailed,
        passes_xz_mm=passes,
        replay_diameters_mm=result,
        svg=svg,
        validation="理想刀尖二维外径与分层切深回放通过；需目标控制器仿真和装夹复核",
    )
