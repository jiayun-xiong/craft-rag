"""Run single-turn and multi-turn end-to-end acceptance evaluation; leave human scoring columns blank."""
import argparse
import csv
import json
import math
from pathlib import Path
import statistics
import threading
import time

import psutil
from src.generation.pipeline import ask, answer_text
from src.retrieval.store import DEFAULT_INDEX, ROOT


def _run_item(row, mode, index):
    turns = row.get("turns")
    if not turns:
        return ask(row["question"], root=index, mode=mode)
    history = []
    answer = None
    for q in turns:
        answer = ask(q, history=history, root=index, mode=mode)
        history = (history + [{"问题": answer["standalone"], "答案": answer_text(answer)}])[-3:]
    return answer


def run(out, dataset=None, mode="rerank", index=DEFAULT_INDEX):
    out.mkdir(parents=True, exist_ok=False)
    ds_path = Path(dataset) if dataset else ROOT / "data/eval/端到端验收.jsonl"
    rows = [json.loads(s) for s in ds_path.read_text(encoding="utf-8").splitlines() if s.strip()]
    proc = psutil.Process()
    samples = []
    stop = threading.Event()

    def sample():
        while not stop.is_set():
            samples.append(proc.memory_info().rss)
            stop.wait(0.1)

    monitor = threading.Thread(target=sample, daemon=True)
    monitor.start()
    results = []
    try:
        with (
            (out / "answers.jsonl").open("w", encoding="utf-8") as log,
            (out / "人工评分.csv").open("w", encoding="utf-8-sig", newline="") as sheet,
        ):
            writer = csv.writer(sheet)
            writer.writerow(
                ["编号", "问题", "参考要点", "回答", "真实引用", "参数/事实正确(0/1)", "引用支持回答(0/1)", "评审人", "说明"]
            )
            for row in rows:
                before = time.perf_counter()
                try:
                    answer = _run_item(row, mode, index)
                except Exception as exc:
                    answer = {"status": "error", "error": type(exc).__name__, "citations": {}, "findings": [], "missing": []}
                expected = set(row.get("pdf_pages") or ([row["pdf_page"]] if row.get("pdf_page") else []))
                found = {int(r["page"]) for r in answer["citations"].values() if r["source"] == row.get("source")}
                record = {
                    "id": row["id"],
                    "is_multiturn": bool(row.get("turns")),
                    "s": round(time.perf_counter() - before, 3),
                    "page_hit": (expected <= found) if row.get("source") else None,
                    "answer": answer,
                }
                results.append(record)
                log.write(json.dumps(record, ensure_ascii=False) + "\n")
                log.flush()
                display_q = " → ".join(row["turns"]) if row.get("turns") else row["question"]
                writer.writerow([
                    row["id"],
                    display_q,
                    row["expected"],
                    answer_text(answer) if answer["status"] != "error" else "服务错误",
                    "；".join(f"{c['source']} p.{c['page']}" for c in answer["citations"].values()),
                    "",
                    "",
                    "",
                    "",
                ])
                sheet.flush()
                print(record["id"], answer["status"], record["s"], record["page_hit"], flush=True)
    finally:
        stop.set()
        monitor.join()
    times = [r["s"] for r in results if r["answer"]["status"] != "error"]
    multiturn = [r for r in results if r["is_multiturn"]]
    stats = dict(
        mode=mode,
        n=len(results),
        median_s=statistics.median(times) if times else None,
        p95_s=sorted(times)[math.ceil(0.95 * len(times)) - 1] if times else None,
        max_s=max(times, default=None),
        within15=sum(t <= 15 for t in times),
        rss_peak_mib=max(samples) / 2**20,
        errors=sum(r["answer"]["status"] == "error" for r in results),
        all_expected_pages=sum(r["page_hit"] is True for r in results),
        multiturn_total=len(multiturn),
        multiturn_page_hits=sum(r["page_hit"] is True for r in multiturn),
        out_of_scope_refusals=sum(r["page_hit"] is None and r["answer"]["status"] == "insufficient" for r in results),
        gated_refusals=sum(r["answer"].get("method") == "gated" for r in results),
    )
    (out / "metrics.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(stats)
    return stats


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--dataset", type=Path, default=None)
    p.add_argument("--mode", choices=["rerank", "hybrid", "dense", "bm25"], default="rerank")
    p.add_argument("--index", type=Path, default=DEFAULT_INDEX)
    a = p.parse_args()
    run(a.out, a.dataset, a.mode, a.index)
