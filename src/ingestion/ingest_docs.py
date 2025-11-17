from __future__ import annotations

import argparse
from io import BytesIO
from pathlib import Path
from typing import List, Dict, Any, Literal

import chromadb
from chromadb.config import Settings
from pypdf import PdfReader
from tqdm import tqdm

from src.core.config import CONFIG
from src.core.minio_utils import load_minio_config, get_minio_client, iter_objects, download_object_bytes
from src.ingestion.chunking import chunk_text
from src.rag.embeddings import embed_texts

SourceType = Literal["minio", "local"]


def load_text_from_pdf_bytes(data: bytes, source: str) -> List[Dict[str, Any]]:
    reader = PdfReader(BytesIO(data))
    docs: List[Dict[str, Any]] = []
    for page_idx, page in enumerate(reader.pages):
        try:
            text = page.extract_text() or ""
        except Exception:
            text = ""
        text = text.strip()
        if not text:
            continue
        docs.append(
            {
                "source": source,
                "page": page_idx,
                "text": text,
            }
        )
    return docs


def load_text_from_plain_bytes(data: bytes, source: str) -> List[Dict[str, Any]]:
    try:
        text = data.decode("utf-8", errors="ignore")
    except Exception:
        text = ""
    text = text.strip()
    if not text:
        return []
    return [
        {
            "source": source,
            "page": 0,
            "text": text,
        }
    ]


def discover_docs_from_minio(prefix_override: str | None = None) -> List[Dict[str, Any]]:
    """
    Discover and stream docs from the MinIO docs bucket.

    - No copying TBs of data into the repo.
    - Limit scope using config.minio.docs_prefix or CLI --prefix.
    """
    cfg = load_minio_config()
    if not cfg.enabled:
        raise RuntimeError("MinIO is disabled in config.minio.enabled; cannot ingest from MinIO.")

    client = get_minio_client()
    supported_exts = {".pdf", ".txt", ".md"}
    all_docs: List[Dict[str, Any]] = []

    prefix = prefix_override if prefix_override is not None else cfg.docs_prefix
    prefix_display = prefix or "(none)"

    print(f"[INGEST] MinIO docs bucket={cfg.docs_bucket}, prefix={prefix_display}")

    object_names = list(iter_objects(client, cfg.docs_bucket, prefix=prefix or None))
    if not object_names:
        print("[INGEST] No objects found under given bucket/prefix.")
        return []

    for object_name in object_names:
        ext = Path(object_name).suffix.lower()
        if ext not in supported_exts:
            continue

        source_uri = f"s3://{cfg.docs_bucket}/{object_name}"
        data = download_object_bytes(client, cfg.docs_bucket, object_name)

        if ext == ".pdf":
            docs = load_text_from_pdf_bytes(data, source=source_uri)
        else:
            docs = load_text_from_plain_bytes(data, source=source_uri)

        all_docs.extend(docs)

    print(f"[INGEST] Loaded {len(all_docs)} document segments from MinIO.")
    return all_docs


def discover_docs_from_local(raw_docs_dir: Path) -> List[Dict[str, Any]]:
    """
    Optional local-only path for very small dev samples.
    Not intended for TB-scale libraries.
    """
    from pypdf import PdfReader as LocalPdfReader  # local import

    supported_exts = {".pdf", ".txt", ".md"}
    all_docs: List[Dict[str, Any]] = []

    print(f"[INGEST] Discovering docs in local dir={raw_docs_dir} ...")

    for path in sorted(raw_docs_dir.rglob("*")):
        if not path.is_file():
            continue
        ext = path.suffix.lower()
        if ext not in supported_exts:
            continue

        source = str(path)
        if ext == ".pdf":
            try:
                reader = LocalPdfReader(str(path))
            except Exception:
                continue
            for page_idx, page in enumerate(reader.pages):
                try:
                    text = page.extract_text() or ""
                except Exception:
                    text = ""
                text = text.strip()
                if not text:
                    continue
                all_docs.append(
                    {
                        "source": source,
                        "page": page_idx,
                        "text": text,
                    }
                )
        else:
            try:
                text = path.read_text(encoding="utf-8", errors="ignore")
            except Exception:
                text = ""
            text = text.strip()
            if not text:
                continue
            all_docs.append(
                {
                    "source": source,
                    "page": 0,
                    "text": text,
                }
            )

    print(f"[INGEST] Loaded {len(all_docs)} document segments from local directory.")
    return all_docs


def get_chroma_collection(persist_dir: Path, collection_name: str = "docs", reset: bool = False):
    """
    For Phase 1, ChromaDB is the vector store backend.

    Later we can refactor this into a pluggable backend (FAISS, etc.)
    without changing ingestion logic.
    """
    persist_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(
        path=str(persist_dir),
        settings=Settings(anonymized_telemetry=False),
    )

    if reset:
        try:
            client.delete_collection(collection_name)
        except Exception:
            pass

    try:
        collection = client.get_collection(collection_name)
    except Exception:
        collection = client.create_collection(collection_name)

    return collection


def ingest_documents(
    source: SourceType = "minio",
    prefix: str | None = None,
    reset: bool = False,
) -> None:
    """
    RAG ingestion pipeline:

        Source (MinIO or local tiny sample) -> load -> chunk -> embed -> Chroma.

    For massive libraries:
        - Set minio.docs_prefix in config/app_config.yaml, or
        - Pass --prefix to limit which subset you index (e.g. "Quran/", "Hadith/").
    """
    cfg = CONFIG

    raw_docs_dir = Path(cfg.get("data", "raw_docs_dir", default="data/raw_docs"))
    processed_dir = Path(cfg.get("data", "processed_dir", default="data/processed"))
    persist_dir = Path(cfg.get("rag", "persist_dir", default="data/vector_store/default"))
    embedding_model_name = cfg.get(
        "rag", "embedding_model_name", default="sentence-transformers/all-MiniLM-L6-v2"
    )
    chunk_size = int(cfg.get("rag", "chunk_size", default=512))
    chunk_overlap = int(cfg.get("rag", "chunk_overlap", default=64))

    processed_dir.mkdir(parents=True, exist_ok=True)

    print(f"[INGEST] Source: {source}")
    print(f"[INGEST] Vector store dir: {persist_dir}")
    print(f"[INGEST] Embedding model: {embedding_model_name}")
    print(f"[INGEST] Chunk size={chunk_size}, overlap={chunk_overlap}")
    print(f"[INGEST] Reset vector store: {reset}")

    if source == "minio":
        docs = discover_docs_from_minio(prefix_override=prefix)
    else:
        raw_docs_dir.mkdir(parents=True, exist_ok=True)
        docs = discover_docs_from_local(raw_docs_dir)

    if not docs:
        print("[INGEST] No documents discovered in chosen source.")
        return

    print(f"[INGEST] Loaded {len(docs)} document segments. Chunking...")

    all_ids: List[str] = []
    all_texts: List[str] = []
    all_metadatas: List[Dict[str, Any]] = []

    counter = 0
    for item in tqdm(docs, desc="Chunking"):
        source = item["source"]
        page = item["page"]
        text = item["text"]

        chunks = chunk_text(text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        if not chunks:
            continue

        source_stem = Path(source).name.replace("/", "_")
        processed_file = processed_dir / f"{source_stem}_page{page}.chunks.txt"
        with processed_file.open("w", encoding="utf-8") as f_out:
            for idx, chunk in enumerate(chunks):
                f_out.write(f"[CHUNK {idx}]\n{chunk}\n\n")

        for idx, chunk in enumerate(chunks):
            chunk_id = f"doc_{counter}"
            counter += 1

            all_ids.append(chunk_id)
            all_texts.append(chunk)
            all_metadatas.append(
                {
                    "source": source,
                    "page": int(page),
                    "chunk_index": int(idx),
                }
            )

    if not all_texts:
        print("[INGEST] No chunks generated; nothing to index.")
        return

    print(f"[INGEST] Generated {len(all_texts)} chunks. Computing embeddings...")
    embeddings = embed_texts(all_texts, model_name=embedding_model_name, batch_size=32)

    print("[INGEST] Connecting to Chroma collection...")
    collection = get_chroma_collection(persist_dir, collection_name="docs", reset=reset)

    total = len(all_texts)
    print(f"[INGEST] Adding {total} chunks to Chroma in batches...")
    max_batch_size = 2000  # well under Chroma's internal limit

    for start in range(0, total, max_batch_size):
        end = min(start + max_batch_size, total)
        batch_ids = all_ids[start:end]
        batch_texts = all_texts[start:end]
        batch_metadatas = all_metadatas[start:end]
        batch_embeddings = embeddings[start:end]

        print(f"[INGEST]   -> Adding batch {start}:{end} ...")
        collection.add(
            ids=batch_ids,
            documents=batch_texts,
            metadatas=batch_metadatas,
            embeddings=batch_embeddings,
        )

    print("[INGEST] Done. Vector store updated. Total chunks:", total)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ingest documents from MinIO (primary) or local tiny dir into ChromaDB."
    )
    parser.add_argument(
        "--source",
        type=str,
        choices=["minio", "local"],
        default="minio",
        help="Where to read docs from (default: minio).",
    )
    parser.add_argument(
        "--prefix",
        type=str,
        default=None,
        help="Optional MinIO object prefix to limit which subset of docs to ingest.",
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Reset (delete/recreate) the Chroma collection before ingesting.",
    )

    args = parser.parse_args()
    ingest_documents(source=args.source, prefix=args.prefix, reset=args.reset)


if __name__ == "__main__":
    main()
