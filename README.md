# Local RAG Tool for LM Studio

A lightweight, fully local RAG (Retrieval-Augmented Generation) system that connects to your LM Studio instance. Ingest your documents, ask questions, get answers grounded in your data — all running on your machine.

## Setup

```bash
pip install -r requirements.txt
```

That's it. No API keys, no cloud services.

**Dependencies:**
- `sentence-transformers` — local embeddings (all-MiniLM-L6-v2, ~80MB, runs on CPU)
- `faiss-cpu` — fast vector similarity search
- `openai` — client for LM Studio's OpenAI-compatible API
- `PyMuPDF` — PDF text extraction
- `beautifulsoup4` — HTML text extraction

## Quick Start

```bash
# 1. Ingest your documents
python rag.py ingest ~/Documents/research/
python rag.py ingest paper.pdf notes.md earnings.csv

# 2. Ask questions (one-shot)
python rag.py ask "What are the key risks mentioned in the 10-K?"

# 3. Interactive chat
python rag.py chat
```

## Commands

| Command | Description |
|---------|-------------|
| `ingest <paths>` | Ingest files or directories (PDF, TXT, MD, CSV, HTML, code) |
| `ask "question"` | One-shot question with LLM response |
| `chat` | Interactive chat mode with slash commands |
| `search "query"` | Search chunks without calling the LLM |
| `list` | List all ingested sources |
| `delete "name"` | Remove a source by filename (partial match) |
| `reset` | Wipe the entire index |
| `status` | Show index statistics |
| `config` | View or update settings |

## Chat Mode Commands

Inside `python rag.py chat`:
- `/sources` — list ingested documents
- `/search X` — search without calling LLM
- `/top N` — change how many chunks to retrieve
- `/quit` — exit

## Supported File Types

PDF, TXT, MD, CSV, HTML, JSON, Python, JavaScript, TypeScript, YAML, TOML, SQL, XML, shell scripts, R, Jupyter notebooks, and more.

## Configuration

```bash
# Point to a different LM Studio URL
python rag.py config --url http://192.168.1.100:1234/v1

# Retrieve more chunks per query
python rag.py config --top-k 8

# Use a different embedding model
python rag.py config --embed-model all-mpnet-base-v2

# Change chunk size
python rag.py config --chunk-size 256

# Custom system prompt
python rag.py config --system-prompt "You are a financial analyst..."
```

Config is stored at `~/.local-rag/config.json`. Edit directly if you prefer.

## How It Works

1. **Ingest** — reads files, splits into overlapping chunks (~512 tokens), embeds each chunk using a local sentence-transformer model, stores vectors in a FAISS index
2. **Query** — embeds your question, finds the top-K most similar chunks via cosine similarity, builds a context window, sends it to your LM Studio model with the question
3. **Answer** — LM Studio generates an answer grounded in the retrieved context, streamed back to your terminal

All data stays on your machine in `~/.local-rag/`.

## LM Studio Setup

1. Open LM Studio, load your model (e.g., Gemma 3 12B)
2. Go to **Developer** tab → Start server (default: `http://localhost:1234`)
3. That's it — the tool connects via the OpenAI-compatible API

## Example Workflows

**SEC Filings Research:**
```bash
python rag.py ingest ~/sec-filings/AAPL-10K-2025.pdf
python rag.py ask "What are Apple's main risk factors?"
```

**Biotech Pipeline Tracking:**
```bash
python rag.py ingest ~/research/pipeline-notes/
python rag.py chat
# Then ask: "Which drugs are in Phase 3 trials?"
```

**Code Documentation:**
```bash
python rag.py ingest ~/projects/options-signal/
python rag.py ask "How does the Monte Carlo simulation work?"
```

**Market Notes:**
```bash
python rag.py ingest ~/notes/ ~/reports/
python rag.py ask "What's the bull case for silver?"
```

## Tips

- **Deduplication** — files are hashed on ingest; re-ingesting the same file is a no-op
- **Re-ingest updated files** — delete the old version first (`rag.py delete "file.pdf"`), then ingest the new one
- **Bigger embedding model** — swap to `all-mpnet-base-v2` (420MB) for better accuracy at the cost of slower embedding
- **More context** — increase `top-k` and `max-context-tokens` in config for longer answers
- **GPU for embeddings** — sentence-transformers will auto-use your CUDA GPU if available, making embedding faster
