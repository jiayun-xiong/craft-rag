"""Retrieval ablation evaluation (BM25 / Dense / RRF / Rerank) with Recall@5 and MRR@5."""
import argparse
import json
from pathlib import Path
from search import search
from src.retrieval.store import DEFAULT_INDEX, ROOT, save


def _first_hit_rank(hits, source, expected_pages):
    for i, h in enumerate(hits, 1):
        if h["source"] == source and int(h["page"]) in expected_pages:
            return i
    return None


def evaluate(m4=False, backend="api", dataset=None, full_ablation=False, bm25_only=False, index=DEFAULT_INDEX):
    questions_path = Path(dataset) if dataset else ROOT / "data/eval/车削开发核对样例.jsonl"
    items = [json.loads(line) for line in questions_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    # Only score in-scope single-turn questions with a ground-truth source.
    items = [q for q in items if q.get("source") and not q.get("turns")]

    results = []
    for q in items:
        expected = set(q.get("pdf_pages") or ([q["pdf_page"]] if q.get("pdf_page") else []))
        if bm25_only:
            routes = search(q["question"], index, "bm25", 5)
        elif full_ablation:
            base = search(q["question"], index, "compare", 5)
            rer = search(q["question"], index, "ablation", 5, backend=backend)
            routes = {
                "bm25": base["bm25"],
                "dense": base["dense"],
                "hybrid": rer["hybrid"],
                "rerank": rer["rerank"],
            }
        else:
            mode = "ablation" if m4 else "compare"
            routes = search(q["question"], index, mode, 5, backend=backend)

        for route, hits in routes.items():
            found = {int(h["page"]) for h in hits if h["source"] == q["source"]}
            row_rank = None
            if q["id"] == "M1-01":
                row_rank = next(
                    (
                        i
                        for i, h in enumerate(hits, 1)
                        if h["source"] == q["source"]
                        and int(h["page"]) == 19
                        and h.get("table") == "p19-t1"
                        and h.get("row") == 2
                    ),
                    None,
                )
            first_rank = _first_hit_rank(hits, q["source"], expected)
            result = dict(
                question=q["id"],
                route=route,
                all_pages_found=expected <= found,
                first_hit_rank=first_rank,
                mrr=round(1.0 / first_rank, 4) if first_rank else 0.0,
                target_row_rank=row_rank,
                evidence_page_hits=sum(h["source"] == q["source"] and int(h["page"]) in expected for h in hits),
                hits=hits,
            )
            print(q["id"], route, result["all_pages_found"], f"MRR={result['mrr']}", row_rank, flush=True)
            results.append(result)

    summary = {}
    for route in dict.fromkeys(r["route"] for r in results):
        subset = [r for r in results if r["route"] == route]
        n = len(subset)
        summary[route] = {
            "questions": n,
            "all_pages_hit": sum(r["all_pages_found"] for r in subset),
            "page_hit_rate": round(sum(r["all_pages_found"] for r in subset) / n, 4) if n else 0.0,
            "mrr_at_5": round(sum(r["mrr"] for r in subset) / n, 4) if n else 0.0,
            "evidence_hits_in_top5": sum(r["evidence_page_hits"] for r in subset),
            "top5_slots": n * 5,
        }
    print("\n=== Ablation Summary ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))

    if full_ablation:
        out = ROOT / "output/ablation"
    elif bm25_only:
        out = ROOT / "output/ablation-bm25"
    else:
        out = ROOT / ("output/M4/" + backend if m4 else "output/M3")
    out.mkdir(parents=True, exist_ok=True)
    save(out / "development-results.json", results)
    save(out / "summary.json", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--m4", action="store_true")
    parser.add_argument("--full-ablation", action="store_true", help="对比 bm25 / dense / hybrid / rerank 四路")
    parser.add_argument("--bm25-only", action="store_true", help="仅运行离线 BM25 基线")
    parser.add_argument("--dataset", type=Path, default=None, help="评测 JSONL 路径")
    parser.add_argument("--index", type=Path, default=DEFAULT_INDEX)
    parser.add_argument("--backend", choices=["api", "local"], default="api")
    args = parser.parse_args()
    evaluate(args.m4, args.backend, args.dataset, args.full_ablation, args.bm25_only, args.index)
