"""Build and incrementally maintain dual indexes (Chroma dense + BM25 sparse)."""
import argparse
import hashlib
import os
from pathlib import Path
import tempfile

import httpx
from src.parsing.parser import PdfParser
from src.retrieval.chunks import page_chunks, parse_page_spec
from src.retrieval.store import (
    DEFAULT_INDEX,
    collection,
    config,
    current_snapshot,
    load,
    save,
    sparse_index,
    vectors,
)


def _publish(chunks, root, model_name, embeddings_by_id=None, dense=True):
    """Write a complete verified snapshot and atomically swap CURRENT."""
    if not chunks:
        raise ValueError("输入没有可索引的文字")
    chunks = sorted(chunks, key=lambda c: (c["source"], int(c["page"]), c["id"]))
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    mode_tag = "M2-v2-dual" if dense else "M2-v2-bm25"
    signature = hashlib.sha256(
        (mode_tag + model_name + "".join(c["id"] for c in chunks)).encode()
    ).hexdigest()
    pointer = root / "CURRENT"
    if pointer.exists():
        current = root / pointer.read_text(encoding="utf8").strip()
        manifest_path = current / "manifest.json"
        if manifest_path.exists() and load(manifest_path).get("signature") == signature:
            return current

    dest = Path(tempfile.mkdtemp(prefix="build-", dir=root))
    ids = {c["id"] for c in chunks}
    if dense:
        cfg = config()
        existing = dict(embeddings_by_id or {})
        missing = [c for c in chunks if c["id"] not in existing]
        if missing:
            with httpx.Client(timeout=45) as client:
                for i in range(0, len(missing), 16):
                    batch = missing[i : i + 16]
                    vecs = vectors(client, cfg, [c["text"] for c in batch])
                    for c, v in zip(batch, vecs):
                        existing[c["id"]] = v
        coll = collection(dest, create=True)
        for i in range(0, len(chunks), 32):
            batch = chunks[i : i + 32]
            coll.add(
                ids=[c["id"] for c in batch],
                documents=[c["text"] for c in batch],
                embeddings=[existing[c["id"]] for c in batch],
                metadatas=[{k: v for k, v in c.items() if k not in ("text", "id")} for c in batch],
            )
        if ids != set(coll.get(include=[])["ids"]):
            raise ValueError("稠密索引 ID 不一致")

    postings = sparse_index(chunks)
    if ids != {i for hits in postings.values() for i, _ in hits}:
        raise ValueError("稀疏索引 ID 不一致")

    pages = sorted({(c["source"], int(c["page"])) for c in chunks})
    save(dest / "chunks.json", {c["id"]: c for c in chunks})
    save(dest / "bm25.json", postings)
    save(
        dest / "manifest.json",
        dict(
            signature=signature,
            model=model_name,
            has_dense=dense,
            chunks=len(chunks),
            pages=pages,
        ),
    )
    tmp = dest / "pointer"
    tmp.write_text(dest.name, encoding="utf8")
    os.replace(tmp, pointer)
    return dest


def _load_existing_vectors(dest, keep_ids):
    if not keep_ids or not (dest / "chroma").exists():
        return {}
    coll = collection(dest)
    got = coll.get(ids=list(keep_ids), include=["embeddings"])
    ids = got.get("ids")
    embs = got.get("embeddings")
    if ids is None or embs is None:
        return {}
    return {cid: [float(x) for x in emb] for cid, emb in zip(ids, embs)}


def build(files, root=DEFAULT_INDEX, dense=True):
    pages = {}
    for path in files:
        path = Path(path)
        parsed = PdfParser().parse(path) if path.suffix.lower() == ".pdf" else load(path)["pages"]
        for page in parsed:
            key = (page["source"], int(page["page"]))
            if key in pages and pages[key] != page:
                raise ValueError(f"页来源冲突: {key}")
            pages[key] = page
    chunks = [c for key in sorted(pages) for c in page_chunks(pages[key])]
    cfg = config()
    return _publish(chunks, root, cfg["EMBED_MODEL"], dense=dense)


def preview_pdf(pdf_path: Path, selected_pages=None):
    """Parse a PDF and produce chunks without touching the active index."""
    pdf_path = Path(pdf_path)
    pages = PdfParser().parse(pdf_path, selected_pages)
    chunks = [c for page in pages for c in page_chunks(page)]
    return {"pages": pages, "chunks": chunks}


def add_pdf(pdf_path: Path, selected_pages=None, root=DEFAULT_INDEX, dense=True, source_name=None):
    """Incrementally add or update pages of a PDF, reusing embeddings for unchanged chunks."""
    pdf_path = Path(pdf_path)
    root = Path(root)
    pages = PdfParser().parse(pdf_path, selected_pages)
    if source_name:
        for page in pages:
            page["source"] = source_name
    new_chunks = [c for page in pages for c in page_chunks(page)]
    if not new_chunks:
        raise ValueError("所选页面没有提取到可索引的文字或表格")

    replaced_keys = {(p["source"], int(p["page"])) for p in pages}
    cfg = config()
    model_name = cfg["EMBED_MODEL"]
    kept_chunks = []
    cached_vectors = {}
    pointer = root / "CURRENT"
    if pointer.exists():
        dest = current_snapshot(root)
        manifest = load(dest / "manifest.json")
        if dense and manifest.get("model") and manifest["model"] != model_name:
            raise ValueError(f"当前索引向量模型为 {manifest['model']}，与配置 {model_name} 不一致")
        old_chunks = load(dest / "chunks.json")
        kept_chunks = [
            c for c in old_chunks.values() if (c["source"], int(c["page"])) not in replaced_keys
        ]
        if dense and manifest.get("has_dense", (dest / "chroma").exists()):
            cached_vectors = _load_existing_vectors(dest, [c["id"] for c in kept_chunks])

    dest = _publish(kept_chunks + new_chunks, root, model_name, cached_vectors, dense=dense)
    return {
        "snapshot": dest.name,
        "added_pages": len(pages),
        "added_chunks": len(new_chunks),
        "total_chunks": len(kept_chunks) + len(new_chunks),
        "has_dense": dense,
    }


def remove_source(source_name: str, root=DEFAULT_INDEX):
    """Remove all chunks belonging to one source document without re-embedding remaining docs."""
    root = Path(root)
    dest = current_snapshot(root)
    manifest = load(dest / "manifest.json")
    old_chunks = load(dest / "chunks.json")
    kept = [c for c in old_chunks.values() if c["source"] != source_name]
    if len(kept) == len(old_chunks):
        raise ValueError(f"知识库中不存在文档：{source_name}")
    if not kept:
        raise ValueError("不能清空最后一份文档，请至少保留一份工艺资料")
    has_dense = manifest.get("has_dense", (dest / "chroma").exists())
    cached = _load_existing_vectors(dest, [c["id"] for c in kept]) if has_dense else {}
    new_dest = _publish(kept, root, manifest.get("model", config()["EMBED_MODEL"]), cached, dense=has_dense)
    return {
        "snapshot": new_dest.name,
        "removed_chunks": len(old_chunks) - len(kept),
        "total_chunks": len(kept),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("files", nargs="*", type=Path, help="M1 JSON 或完整文本型 PDF")
    p.add_argument("--index", type=Path, default=DEFAULT_INDEX)
    p.add_argument("--add", type=Path, help="增量追加单份 PDF")
    p.add_argument("--pages", type=str, default=None, help="配合 --add 使用的页码，如 1-3,19")
    p.add_argument("--remove", type=str, default=None, help="从当前知识库移除指定文件名")
    p.add_argument("--bm25-only", action="store_true", help="仅构建 BM25 稀疏索引（无需向量 API）")
    args = p.parse_args()
    if args.add:
        print(add_pdf(args.add, parse_page_spec(args.pages), args.index, dense=not args.bm25_only))
    elif args.remove:
        print(remove_source(args.remove, args.index))
    elif args.files:
        print(build(args.files, args.index, dense=not args.bm25_only))
    else:
        p.error("请提供输入文件，或使用 --add / --remove")
