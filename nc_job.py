import argparse
from pathlib import Path
import json
from tempfile import mkdtemp
from src.nc.turning import Setup, compile_job


def export(dxf, setup, parent, mode="rerank"):
    nc, report = compile_job(dxf, setup, mode=mode)
    parent.mkdir(exist_ok=True, parents=True)
    dest = Path(mkdtemp(prefix="job-", dir=parent))
    svg = report.pop("svg", "")
    (dest / "O0701.nc").write_text(nc, encoding="ascii")
    (dest / "工序卡.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    if svg:
        (dest / "刀路回放.svg").write_text(svg, encoding="utf-8")
    return dest


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dxf", type=Path)
    p.add_argument("setup", type=Path)
    p.add_argument("--mode", choices=["rerank", "hybrid", "dense", "bm25"], default="rerank")
    p.add_argument("--out", type=Path, default=Path("output/jobs"))
    a = p.parse_args()
    print(export(a.dxf, Setup.model_validate_json(a.setup.read_text(encoding="utf-8")), a.out, mode=a.mode))
