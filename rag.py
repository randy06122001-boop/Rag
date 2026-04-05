#!/usr/bin/env python3
"""
Local RAG Tool — Retrieval-Augmented Generation for LM Studio
==============================================================
A lightweight, fully local RAG system designed for daily use.
Ingests PDFs, TXT, MD, CSV, and HTML files. Stores embeddings in FAISS.
Queries your local LM Studio instance for answers grounded in your documents.

Usage:
    python rag.py ingest /path/to/docs          # Ingest a folder or file
    python rag.py ask "your question here"       # One-shot query
    python rag.py chat                           # Interactive chat mode
    python rag.py search "keyword"               # Search without LLM
    python rag.py list                           # List ingested sources
    python rag.py delete "filename.pdf"          # Remove a source
    python rag.py reset                          # Wipe the entire index
    python rag.py status                         # Show index stats

Connects to LM Studio at http://localhost:1234/v1 by default.
Set LM_STUDIO_URL env var to override.
"""

import os
import sys
import json
import hashlib
import argparse
import textwrap
import time
from pathlib import Path
from datetime import datetime
from typing import Optional

import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from openai import OpenAI

# ──────────────────────────────────────────────
#  CONFIG
# ──────────────────────────────────────────────

RAG_DIR = Path.home() / ".local-rag"
INDEX_PATH = RAG_DIR / "faiss.index"
META_PATH = RAG_DIR / "metadata.json"
CONFIG_PATH = RAG_DIR / "config.json"

DEFAULT_CONFIG = {
    "lm_studio_url": "http://localhost:1234/v1",
    "lm_studio_model": "local-model",           # LM Studio ignores this but the client needs it
    "embedding_model": "all-MiniLM-L6-v2",      # ~80MB, fast, runs on CPU
    "chunk_size": 512,                           # tokens (approx chars / 4)
    "chunk_overlap": 64,
    "top_k": 5,                                  # chunks retrieved per query
    "max_context_tokens": 3000,                  # max context sent to LLM
    "system_prompt": (
        "You are a precise research assistant. Answer the user's question "
        "using ONLY the provided context. If the context does not contain "
        "enough information, say so clearly. Cite the source filename when "
        "possible. Be concise."
    ),
}

# ──────────────────────────────────────────────
#  HELPERS
# ──────────────────────────────────────────────

def load_config() -> dict:
    """Load or create config."""
    RAG_DIR.mkdir(parents=True, exist_ok=True)
    if CONFIG_PATH.exists():
        with open(CONFIG_PATH) as f:
            saved = json.load(f)
        # Merge with defaults for any new keys
        merged = {**DEFAULT_CONFIG, **saved}
        return merged
    else:
        with open(CONFIG_PATH, "w") as f:
            json.dump(DEFAULT_CONFIG, f, indent=2)
        return DEFAULT_CONFIG.copy()


def save_config(cfg: dict):
    with open(CONFIG_PATH, "w") as f:
        json.dump(cfg, f, indent=2)


def file_hash(path: str) -> str:
    """SHA256 of file contents for dedup."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def load_metadata() -> dict:
    """Load chunk metadata store."""
    if META_PATH.exists():
        with open(META_PATH) as f:
            return json.load(f)
    return {"chunks": [], "sources": {}}


def save_metadata(meta: dict):
    with open(META_PATH, "w") as f:
        json.dump(meta, f, indent=2)


# ──────────────────────────────────────────────
#  DOCUMENT READERS
# ──────────────────────────────────────────────

def read_pdf(path: str) -> str:
    """Extract text from PDF using PyMuPDF (fitz)."""
    try:
        import fitz  # PyMuPDF
        doc = fitz.open(path)
        text = ""
        for page in doc:
            text += page.get_text()
        doc.close()
        return text
    except ImportError:
        # Fallback to pdfplumber
        try:
            import pdfplumber
            text = ""
            with pdfplumber.open(path) as pdf:
                for page in pdf.pages:
                    t = page.extract_text()
                    if t:
                        text += t + "\n"
            return text
        except ImportError:
            print("  [!] Install PyMuPDF or pdfplumber for PDF support: pip install PyMuPDF")
            return ""


def read_csv(path: str) -> str:
    """Read CSV and convert rows to readable text."""
    import csv
    rows = []
    with open(path, newline="", encoding="utf-8", errors="replace") as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader):
            line = " | ".join(f"{k}: {v}" for k, v in row.items() if v)
            rows.append(line)
            if i > 5000:  # safety cap
                rows.append(f"... truncated at {i} rows")
                break
    return "\n".join(rows)


def read_html(path: str) -> str:
    """Strip HTML tags and return text."""
    try:
        from bs4 import BeautifulSoup
        with open(path, encoding="utf-8", errors="replace") as f:
            soup = BeautifulSoup(f.read(), "html.parser")
        return soup.get_text(separator="\n", strip=True)
    except ImportError:
        import re
        with open(path, encoding="utf-8", errors="replace") as f:
            raw = f.read()
        return re.sub(r"<[^>]+>", " ", raw)


def read_file(path: str) -> str:
    """Dispatch to the right reader based on extension."""
    ext = Path(path).suffix.lower()
    if ext == ".pdf":
        return read_pdf(path)
    elif ext == ".csv":
        return read_csv(path)
    elif ext in (".html", ".htm"):
        return read_html(path)
    elif ext in (".txt", ".md", ".markdown", ".rst", ".log", ".json", ".py",
                 ".js", ".ts", ".yaml", ".yml", ".toml", ".ini", ".cfg",
                 ".xml", ".sql", ".sh", ".bat", ".r", ".ipynb"):
        with open(path, encoding="utf-8", errors="replace") as f:
            return f.read()
    else:
        # Try reading as text
        try:
            with open(path, encoding="utf-8", errors="replace") as f:
                return f.read()
        except Exception:
            print(f"  [!] Skipping unsupported file: {path}")
            return ""


# ──────────────────────────────────────────────
#  CHUNKING
# ──────────────────────────────────────────────

def chunk_text(text: str, chunk_size: int = 512, overlap: int = 64) -> list[str]:
    """
    Split text into overlapping chunks by character count.
    Tries to split on paragraph/sentence boundaries when possible.
    """
    if not text.strip():
        return []

    # Normalize whitespace
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # Target character counts (approx 4 chars per token)
    char_size = chunk_size * 4
    char_overlap = overlap * 4

    chunks = []
    start = 0
    while start < len(text):
        end = start + char_size

        # If not at the end, try to break at a paragraph or sentence
        if end < len(text):
            # Look for paragraph break
            para_break = text.rfind("\n\n", start + char_size // 2, end)
            if para_break != -1:
                end = para_break + 2
            else:
                # Look for sentence break
                for sep in [". ", ".\n", "! ", "?\n", "? ", "!\n"]:
                    sent_break = text.rfind(sep, start + char_size // 2, end)
                    if sent_break != -1:
                        end = sent_break + len(sep)
                        break

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        # Move forward with overlap
        start = end - char_overlap
        if start >= len(text):
            break

    return chunks


# ──────────────────────────────────────────────
#  EMBEDDING + INDEX
# ──────────────────────────────────────────────

_embed_model = None

def get_embed_model(cfg: dict) -> SentenceTransformer:
    """Lazy-load embedding model."""
    global _embed_model
    if _embed_model is None:
        model_name = cfg["embedding_model"]
        print(f"  Loading embedding model: {model_name} ...")
        _embed_model = SentenceTransformer(model_name)
    return _embed_model


def embed_texts(texts: list[str], cfg: dict) -> np.ndarray:
    """Embed a list of text chunks."""
    model = get_embed_model(cfg)
    embeddings = model.encode(texts, show_progress_bar=len(texts) > 50,
                              normalize_embeddings=True)
    return embeddings.astype("float32")


def load_index() -> Optional[faiss.IndexFlatIP]:
    """Load FAISS index from disk."""
    if INDEX_PATH.exists():
        return faiss.read_index(str(INDEX_PATH))
    return None


def save_index(index: faiss.IndexFlatIP):
    faiss.write_index(index, str(INDEX_PATH))


# ──────────────────────────────────────────────
#  INGEST
# ──────────────────────────────────────────────

SUPPORTED_EXTENSIONS = {
    ".pdf", ".txt", ".md", ".markdown", ".rst", ".csv",
    ".html", ".htm", ".log", ".json", ".py", ".js", ".ts",
    ".yaml", ".yml", ".toml", ".ini", ".cfg", ".xml",
    ".sql", ".sh", ".bat", ".r", ".ipynb",
}


def ingest(paths: list[str], cfg: dict):
    """Ingest files or directories into the RAG index."""
    meta = load_metadata()
    index = load_index()

    # Collect files
    files_to_process = []
    for p in paths:
        p = os.path.expanduser(p)
        if os.path.isdir(p):
            for root, _dirs, files in os.walk(p):
                for fname in files:
                    fpath = os.path.join(root, fname)
                    if Path(fpath).suffix.lower() in SUPPORTED_EXTENSIONS:
                        files_to_process.append(fpath)
        elif os.path.isfile(p):
            files_to_process.append(p)
        else:
            print(f"  [!] Not found: {p}")

    if not files_to_process:
        print("  No supported files found.")
        return

    print(f"\n  Found {len(files_to_process)} file(s) to process.\n")

    all_new_chunks = []
    all_new_meta = []

    for fpath in files_to_process:
        fname = os.path.basename(fpath)
        fhash = file_hash(fpath)

        # Skip if already ingested (same hash)
        if fhash in meta.get("sources", {}):
            print(f"  [skip] {fname} (already indexed)")
            continue

        print(f"  [read] {fname} ...", end=" ", flush=True)
        text = read_file(fpath)
        if not text.strip():
            print("(empty)")
            continue

        chunks = chunk_text(text, cfg["chunk_size"], cfg["chunk_overlap"])
        print(f"({len(chunks)} chunks)")

        for i, chunk in enumerate(chunks):
            all_new_chunks.append(chunk)
            all_new_meta.append({
                "source": fname,
                "path": os.path.abspath(fpath),
                "hash": fhash,
                "chunk_index": i,
                "total_chunks": len(chunks),
                "ingested_at": datetime.now().isoformat(),
            })

    if not all_new_chunks:
        print("\n  Nothing new to ingest.")
        return

    # Embed
    print(f"\n  Embedding {len(all_new_chunks)} chunks ...")
    embeddings = embed_texts(all_new_chunks, cfg)
    dim = embeddings.shape[1]

    # Create or extend FAISS index
    if index is None:
        index = faiss.IndexFlatIP(dim)  # Inner product (cosine sim with normalized vecs)

    index.add(embeddings)

    # Update metadata
    for i, m in enumerate(all_new_meta):
        meta["chunks"].append({**m, "text": all_new_chunks[i]})
        meta["sources"][m["hash"]] = {
            "source": m["source"],
            "path": m["path"],
            "ingested_at": m["ingested_at"],
        }

    save_index(index)
    save_metadata(meta)
    print(f"\n  Done. Index now has {index.ntotal} chunks from {len(meta['sources'])} source(s).\n")


# ──────────────────────────────────────────────
#  SEARCH / RETRIEVE
# ──────────────────────────────────────────────

def search(query: str, cfg: dict, top_k: int = None) -> list[dict]:
    """Search the index and return top matching chunks with scores."""
    index = load_index()
    meta = load_metadata()

    if index is None or index.ntotal == 0:
        print("  [!] Index is empty. Run `rag.py ingest` first.")
        return []

    k = top_k or cfg["top_k"]
    k = min(k, index.ntotal)

    query_vec = embed_texts([query], cfg)
    scores, indices = index.search(query_vec, k)

    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx < len(meta["chunks"]):
            chunk_meta = meta["chunks"][idx]
            results.append({
                "text": chunk_meta["text"],
                "source": chunk_meta["source"],
                "path": chunk_meta.get("path", ""),
                "chunk_index": chunk_meta["chunk_index"],
                "score": float(score),
            })

    return results


# ──────────────────────────────────────────────
#  LLM QUERY
# ──────────────────────────────────────────────

def build_context(results: list[dict], max_chars: int = 12000) -> str:
    """Build context string from search results."""
    context_parts = []
    total = 0
    for r in results:
        header = f"[Source: {r['source']} | Chunk {r['chunk_index']} | Score: {r['score']:.3f}]"
        part = f"{header}\n{r['text']}\n"
        if total + len(part) > max_chars:
            break
        context_parts.append(part)
        total += len(part)
    return "\n---\n".join(context_parts)


def query_llm(question: str, cfg: dict, show_sources: bool = True) -> str:
    """Search index, build context, query LM Studio."""
    results = search(question, cfg)
    if not results:
        return "No relevant documents found in the index."

    context = build_context(results, cfg["max_context_tokens"] * 4)

    # Build messages
    messages = [
        {"role": "system", "content": cfg["system_prompt"]},
        {"role": "user", "content": (
            f"Context:\n{context}\n\n"
            f"---\n"
            f"Question: {question}"
        )},
    ]

    # Call LM Studio
    client = OpenAI(
        base_url=cfg["lm_studio_url"],
        api_key="lm-studio",  # LM Studio doesn't validate this
    )

    try:
        response = client.chat.completions.create(
            model=cfg["lm_studio_model"],
            messages=messages,
            temperature=0.3,
            max_tokens=1024,
            stream=True,
        )

        # Stream the response
        answer = ""
        for chunk in response:
            delta = chunk.choices[0].delta
            if delta.content:
                print(delta.content, end="", flush=True)
                answer += delta.content
        print()  # newline after stream

    except Exception as e:
        return f"\n  [!] LM Studio connection failed: {e}\n  Make sure LM Studio is running with the server enabled at {cfg['lm_studio_url']}"

    # Show sources
    if show_sources:
        sources = set(r["source"] for r in results)
        print(f"\n  Sources: {', '.join(sources)}")
        print(f"  Top score: {results[0]['score']:.3f}")

    return answer


# ──────────────────────────────────────────────
#  MANAGEMENT COMMANDS
# ──────────────────────────────────────────────

def list_sources():
    """List all ingested sources."""
    meta = load_metadata()
    if not meta["sources"]:
        print("  No sources ingested yet.")
        return

    print(f"\n  {'Source':<40} {'Chunks':>8}  {'Ingested At':<20}")
    print(f"  {'─' * 40} {'─' * 8}  {'─' * 20}")

    # Count chunks per source
    chunk_counts = {}
    for c in meta["chunks"]:
        src = c["source"]
        chunk_counts[src] = chunk_counts.get(src, 0) + 1

    for h, info in meta["sources"].items():
        name = info["source"]
        count = chunk_counts.get(name, 0)
        ingested = info["ingested_at"][:19]
        print(f"  {name:<40} {count:>8}  {ingested}")

    total = sum(chunk_counts.values())
    print(f"\n  Total: {len(meta['sources'])} source(s), {total} chunk(s)\n")


def delete_source(name: str):
    """Remove a source and its chunks from the index."""
    meta = load_metadata()

    # Find matching source(s)
    to_remove_hashes = set()
    for h, info in meta["sources"].items():
        if name.lower() in info["source"].lower():
            to_remove_hashes.add(h)

    if not to_remove_hashes:
        print(f"  [!] No source matching '{name}' found.")
        return

    # Filter chunks
    remaining_chunks = [c for c in meta["chunks"] if c["hash"] not in to_remove_hashes]
    removed_count = len(meta["chunks"]) - len(remaining_chunks)

    # Remove sources
    for h in to_remove_hashes:
        src_name = meta["sources"][h]["source"]
        del meta["sources"][h]
        print(f"  Removed: {src_name}")

    meta["chunks"] = remaining_chunks

    # Rebuild FAISS index
    if remaining_chunks:
        cfg = load_config()
        texts = [c["text"] for c in remaining_chunks]
        print(f"  Re-embedding {len(texts)} remaining chunks ...")
        embeddings = embed_texts(texts, cfg)
        dim = embeddings.shape[1]
        new_index = faiss.IndexFlatIP(dim)
        new_index.add(embeddings)
        save_index(new_index)
    else:
        # Delete index file
        if INDEX_PATH.exists():
            INDEX_PATH.unlink()

    save_metadata(meta)
    print(f"  Removed {removed_count} chunk(s). Index rebuilt.\n")


def reset_index():
    """Wipe everything."""
    for f in [INDEX_PATH, META_PATH]:
        if f.exists():
            f.unlink()
    print("  Index and metadata cleared.\n")


def show_status():
    """Show index statistics."""
    meta = load_metadata()
    index = load_index()
    cfg = load_config()

    total_chunks = len(meta.get("chunks", []))
    total_sources = len(meta.get("sources", {}))
    index_size = INDEX_PATH.stat().st_size if INDEX_PATH.exists() else 0

    print(f"\n  RAG Index Status")
    print(f"  {'─' * 40}")
    print(f"  Sources:         {total_sources}")
    print(f"  Chunks:          {total_chunks}")
    print(f"  Index vectors:   {index.ntotal if index else 0}")
    print(f"  Index size:      {index_size / 1024 / 1024:.1f} MB")
    print(f"  Embedding model: {cfg['embedding_model']}")
    print(f"  LM Studio URL:   {cfg['lm_studio_url']}")
    print(f"  Chunk size:      {cfg['chunk_size']} tokens")
    print(f"  Top-K:           {cfg['top_k']}")
    print(f"  Data dir:        {RAG_DIR}")
    print()


# ──────────────────────────────────────────────
#  INTERACTIVE CHAT
# ──────────────────────────────────────────────

def chat_mode(cfg: dict):
    """Interactive chat loop with history."""
    print("\n  ╔══════════════════════════════════════╗")
    print("  ║       Local RAG — Chat Mode          ║")
    print("  ╠══════════════════════════════════════╣")
    print("  ║  Type your question and press Enter  ║")
    print("  ║  Commands:                           ║")
    print("  ║    /sources  — list sources           ║")
    print("  ║    /search X — search without LLM    ║")
    print("  ║    /top N    — set top-K              ║")
    print("  ║    /quit     — exit                   ║")
    print("  ╚══════════════════════════════════════╝\n")

    index = load_index()
    if index is None or index.ntotal == 0:
        print("  [!] Index is empty. Run `python rag.py ingest /path/to/docs` first.\n")

    while True:
        try:
            question = input("  You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n  Bye.\n")
            break

        if not question:
            continue

        if question.lower() in ("/quit", "/exit", "/q"):
            print("  Bye.\n")
            break
        elif question.lower() == "/sources":
            list_sources()
            continue
        elif question.lower().startswith("/search "):
            query = question[8:].strip()
            results = search(query, cfg)
            for i, r in enumerate(results, 1):
                print(f"\n  [{i}] {r['source']} (score: {r['score']:.3f})")
                print(f"      {r['text'][:200]}...")
            print()
            continue
        elif question.lower().startswith("/top "):
            try:
                new_k = int(question[5:].strip())
                cfg["top_k"] = new_k
                print(f"  Top-K set to {new_k}\n")
            except ValueError:
                print("  [!] Usage: /top 5\n")
            continue

        print()
        print("  AI: ", end="", flush=True)
        query_llm(question, cfg)
        print()


# ──────────────────────────────────────────────
#  CLI
# ──────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Local RAG Tool for LM Studio",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent("""
        Examples:
          python rag.py ingest ~/Documents/research/
          python rag.py ingest paper.pdf notes.md data.csv
          python rag.py ask "What are the key findings in the Q4 report?"
          python rag.py chat
          python rag.py search "VIX volatility"
          python rag.py list
          python rag.py delete "old_report.pdf"
          python rag.py reset
          python rag.py status
          python rag.py config --url http://localhost:1234/v1 --top-k 8
        """),
    )

    subparsers = parser.add_subparsers(dest="command")

    # ingest
    p_ingest = subparsers.add_parser("ingest", help="Ingest files or directories")
    p_ingest.add_argument("paths", nargs="+", help="Files or directories to ingest")

    # ask
    p_ask = subparsers.add_parser("ask", help="Ask a one-shot question")
    p_ask.add_argument("question", help="Your question")

    # chat
    subparsers.add_parser("chat", help="Interactive chat mode")

    # search
    p_search = subparsers.add_parser("search", help="Search without LLM")
    p_search.add_argument("query", help="Search query")
    p_search.add_argument("-k", type=int, default=None, help="Number of results")

    # list
    subparsers.add_parser("list", help="List ingested sources")

    # delete
    p_del = subparsers.add_parser("delete", help="Remove a source")
    p_del.add_argument("name", help="Source filename (partial match)")

    # reset
    subparsers.add_parser("reset", help="Wipe the entire index")

    # status
    subparsers.add_parser("status", help="Show index stats")

    # config
    p_cfg = subparsers.add_parser("config", help="Update configuration")
    p_cfg.add_argument("--url", help="LM Studio server URL")
    p_cfg.add_argument("--model", help="Model name (usually 'local-model')")
    p_cfg.add_argument("--embed-model", help="Sentence-transformers model name")
    p_cfg.add_argument("--chunk-size", type=int, help="Chunk size in tokens")
    p_cfg.add_argument("--chunk-overlap", type=int, help="Chunk overlap in tokens")
    p_cfg.add_argument("--top-k", type=int, help="Number of chunks to retrieve")
    p_cfg.add_argument("--system-prompt", help="System prompt for the LLM")

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        return

    cfg = load_config()

    if args.command == "ingest":
        ingest(args.paths, cfg)

    elif args.command == "ask":
        print()
        print("  AI: ", end="", flush=True)
        query_llm(args.question, cfg)
        print()

    elif args.command == "chat":
        chat_mode(cfg)

    elif args.command == "search":
        results = search(args.query, cfg, top_k=args.k)
        if results:
            for i, r in enumerate(results, 1):
                print(f"\n  [{i}] {r['source']} (score: {r['score']:.3f}, chunk {r['chunk_index']})")
                # Show a preview
                preview = r["text"][:300].replace("\n", " ")
                print(f"      {preview}...")
        else:
            print("  No results.")
        print()

    elif args.command == "list":
        list_sources()

    elif args.command == "delete":
        delete_source(args.name)

    elif args.command == "reset":
        confirm = input("  Are you sure you want to wipe the entire index? (y/N): ")
        if confirm.lower() == "y":
            reset_index()
        else:
            print("  Cancelled.\n")

    elif args.command == "status":
        show_status()

    elif args.command == "config":
        changed = False
        if args.url:
            cfg["lm_studio_url"] = args.url
            changed = True
        if args.model:
            cfg["lm_studio_model"] = args.model
            changed = True
        if args.embed_model:
            cfg["embedding_model"] = args.embed_model
            changed = True
        if args.chunk_size:
            cfg["chunk_size"] = args.chunk_size
            changed = True
        if args.chunk_overlap:
            cfg["chunk_overlap"] = args.chunk_overlap
            changed = True
        if args.top_k:
            cfg["top_k"] = args.top_k
            changed = True
        if args.system_prompt:
            cfg["system_prompt"] = args.system_prompt
            changed = True

        if changed:
            save_config(cfg)
            print("  Config updated.\n")
        else:
            print(f"\n  Current config ({CONFIG_PATH}):\n")
            for k, v in cfg.items():
                val = v if len(str(v)) < 60 else str(v)[:60] + "..."
                print(f"    {k}: {val}")
            print()


if __name__ == "__main__":
    main()
