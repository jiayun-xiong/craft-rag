import json
import math
import os
import re
import unicodedata
from pathlib import Path

from src.model_settings import effective_config

import chromadb
from chromadb.config import Settings
from dotenv import dotenv_values
import httpx
import jieba
from rank_bm25 import BM25Okapi

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INDEX = ROOT / "output/M2"
PATTERN = re.compile(r"[a-z0-9]+(?:[.-][a-z0-9]+)*|[\u3400-\u9fff]+", re.I)


def tokenize(text):
    text = unicodedata.normalize("NFKC", text).lower()
    text = re.sub(r"(\d)[～~─–—至](?=\d)", r"\1 ", text)
    tokens = []
    for word in PATTERN.findall(text):
        tokens.extend(jieba.lcut_for_search(word) if word[0] >= "\u3400" else [word])
    return tokens


def sparse_index(chunks):
    corpus = [tokenize(c["text"]) for c in chunks]
    model = BM25Okapi(corpus)
    postings = {}
    for i, freq in enumerate(model.doc_freqs):
        norm = model.k1 * (1 - model.b + model.b * model.doc_len[i] / model.avgdl)
        for term, count in freq.items():
            weight = model.idf[term] * count * (1 + model.k1) / (count + norm)
            postings.setdefault(term, []).append((chunks[i]["id"], weight))
    return postings


def sparse_search(postings, query, k):
    scores = {}
    for term in tokenize(query):
        for cid, value in postings.get(term, []):
            scores[cid] = scores.get(cid, 0) + value
    return sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))[:k]


def config():
    return effective_config({**dotenv_values(ROOT / ".env"), **os.environ})


def vectors(client, cfg, texts):
    resp = client.post(cfg["SILICONFLOW_API_BASE"].rstrip("/") + "/embeddings",
                       headers={"Authorization": "Bearer " + cfg["SILICONFLOW_API_KEY"]},
                       json={"model": cfg["EMBED_MODEL"], "input": texts})
    resp.raise_for_status()
    rows = sorted(resp.json()["data"], key=lambda r: r["index"])
    if [r["index"] for r in rows] != list(range(len(texts))):
        raise ValueError("嵌入返回顺序或条数错误")
    result = [r["embedding"] for r in rows]
    if any(len(v) != 1024 or not all(math.isfinite(x) for x in v) for v in result):
        raise ValueError("嵌入维度或数值无效")
    return result


def collection(path, create=False):
    db = chromadb.PersistentClient(path=str(path/"chroma"), settings=Settings(anonymized_telemetry=False))
    if create:
        return db.create_collection("craft_chunks", embedding_function=None,
                                    metadata={"hnsw:space":"cosine"})
    return db.get_collection("craft_chunks", embedding_function=None)


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf8")


def current_snapshot(root=DEFAULT_INDEX):
    pointer = Path(root) / "CURRENT"
    if not pointer.exists():
        raise FileNotFoundError("知识库尚未建库，请先执行入库或上传 PDF")
    return Path(root) / pointer.read_text(encoding="utf8").strip()


def library_summary(root=DEFAULT_INDEX):
    """Return structured stats and per-document inventory for the active snapshot."""
    root = Path(root)
    pointer = root / "CURRENT"
    if not pointer.exists():
        return {
            "snapshot": None,
            "model": config().get("EMBED_MODEL", ""),
            "has_dense": False,
            "total_chunks": 0,
            "text_chunks": 0,
            "table_rows": 0,
            "total_pages": 0,
            "documents": [],
        }
    dest = current_snapshot(root)
    manifest = load(dest / "manifest.json")
    chunks = load(dest / "chunks.json")
    by_doc = {}
    for c in chunks.values():
        src = c["source"]
        entry = by_doc.setdefault(src, {"source": src, "pages": set(), "text_chunks": 0, "table_rows": 0})
        entry["pages"].add(int(c["page"]))
        if c.get("kind") == "table_row":
            entry["table_rows"] += 1
        else:
            entry["text_chunks"] += 1
    documents = []
    for src in sorted(by_doc):
        item = by_doc[src]
        pages = sorted(item["pages"])
        documents.append({
            "source": src,
            "pages": pages,
            "page_count": len(pages),
            "text_chunks": item["text_chunks"],
            "table_rows": item["table_rows"],
            "total_chunks": item["text_chunks"] + item["table_rows"],
        })
    return {
        "snapshot": dest.name,
        "model": manifest.get("model", ""),
        "has_dense": manifest.get("has_dense", (dest / "chroma").exists()),
        "total_chunks": len(chunks),
        "text_chunks": sum(d["text_chunks"] for d in documents),
        "table_rows": sum(d["table_rows"] for d in documents),
        "total_pages": sum(d["page_count"] for d in documents),
        "documents": documents,
    }
