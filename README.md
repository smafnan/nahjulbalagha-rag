# Nahjul Balagha RAG

Answers questions **strictly and only from Nahjul Balagha** — verbatim passages
with citations, and an honest decline when the book doesn't address the topic.

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![scikit--learn](https://img.shields.io/badge/retrieval-TF--IDF%20%2B%20scikit--learn-orange)
![FastAPI](https://img.shields.io/badge/web-FastAPI-009688)
![License](https://img.shields.io/badge/license-MIT-green)

> **Bonus project** (beyond the AI Engineer Roadmap). Shares its retrieval
> engine (`groundedrag`) with the companion `quran-rag` project — point it at
> any single source text and it answers only from that source.

## What it does

- **Retrieval**: TF-IDF + cosine similarity over the corpus (offline, no
  downloads, no embedding model).
- **Relevance gate**: if nothing clears a similarity threshold, the system
  says so instead of forcing a weak match — this is what makes it *honest*.
- **Default answer mode (no LLM)**: returns the relevant passages
  **verbatim** with their citations (Sermon / Letter / Saying number). This is
  trivially faithful — it *is* the book's words.
- **Optional compose mode (LLM)**: an Anthropic model writes a prose answer,
  but under a grounding prompt that forbids outside knowledge and requires a
  citation for every statement.
- **Web UI**: a React + Tailwind search interface (served by the same FastAPI
  app) with sample prompts, cited result cards, and a graceful "not addressed
  in the book" state.

## Architecture

```mermaid
flowchart LR
    CLI["ask.py (CLI)"] --> ENGINE
    UI["Web UI (React)"] -->|"POST /api/ask"| API["api.py (FastAPI)"]
    API --> ENGINE

    subgraph ENGINE["groundedrag engine"]
        direction TB
        LOAD["load_corpus()\n(JSONL -> Passage list)"] --> RET["Retriever\n(TF-IDF + cosine)"]
        RET --> GATE{"relevance gate\nmin_score = 0.05"}
        GATE -->|"no hits"| DECLINE["Answer(found=False)\n'not addressed in the book'"]
        GATE -->|"hits"| MODE{"compose?"}
        MODE -->|"default"| VERBATIM["verbatim passages\n+ citations"]
        MODE -->|"--compose + llm"| LLM["LLM.complete()\nstrict grounding prompt"]
    end
```

`src/groundedrag/` holds the reusable engine (`corpus.py`, `retriever.py`,
`answer.py`, `providers.py`); `ask.py` and `api.py` are thin entry points that
wire it to a CLI and a web API respectively.

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate   # Win: .\.venv\Scripts\activate
pip install -e ".[dev]"

python ask.py "What does it say about knowledge and wealth?"
#   [Saying 131] Knowledge is better than wealth. Knowledge guards you ...
#   Sources: Saying 131, Saying 113

pytest -q   # 9 tests
```

Compose a grounded prose answer with an LLM (requires an Anthropic API key):

```bash
pip install -e ".[anthropic]"
python ask.py "..." --provider anthropic --api-key sk-ant-... --compose
# or: export ANTHROPIC_API_KEY=sk-ant-...
```

### Web UI

```bash
pip install -e ".[web]"
uvicorn api:app --reload          # open http://localhost:8000
```

The committed `web/dist` means `uvicorn api:app` works straight from a clone,
with no Node toolchain required. To develop or rebuild the frontend:

```bash
cd web && npm install && npm run build
```

**CORS**: allowed origins default to `http://localhost:5173` (Vite dev
server) and `http://localhost:8000` (the FastAPI app itself), so local dev
works with no configuration. To allow other origins (e.g. a deployed
frontend), set `ALLOWED_ORIGINS` to a comma-separated list before starting
the server:

```bash
export ALLOWED_ORIGINS="https://your-frontend.example.com,http://localhost:5173"
```

## Project structure

```
ask.py                              # CLI entry point
api.py                              # FastAPI app: /api/info, /api/ask, serves web/dist
src/groundedrag/
  corpus.py                         # Passage dataclass + JSONL loader
  retriever.py                      # TF-IDF retriever + relevance gate
  answer.py                         # GroundedAnswerer: verbatim or LLM-composed answers
  providers.py                      # LLM abstraction: MockLLM (tests) + AnthropicLLM
data/nahjulbalagha_sample.jsonl     # 10-passage sample corpus (placeholder)
tests/test_nahjul_rag.py            # engine tests, incl. grounding guarantees
tests/test_api.py                   # FastAPI TestClient tests for /api/info, /api/ask
web/                                # React + Tailwind + Vite frontend (web/dist is prebuilt & committed)
```

## Add the full text

Ships a small sample (`data/nahjulbalagha_sample.jsonl`) so it runs
immediately. Replace it with the full translation you trust — one JSON object
per line:

```json
{"ref": "Sermon 1", "text": "Praise is due to Allah whose worth cannot be ..."}
```

Use any reference scheme you like in `ref` (Sermon / Letter / Saying numbers);
the system cites whatever you provide. No code changes needed.

## Key design decisions

- **TF-IDF over embeddings**: no model download, no GPU, deterministic, and
  more than sufficient for exact-citation retrieval over a single fixed text.
- **Relevance gate is a hard cutoff, not a soft ranking signal**: retrieval
  either clears the threshold or the system declines — there is no "best
  guess" fallback, by design.
- **Verbatim-by-default**: the no-LLM path can never hallucinate because it
  never generates text; the LLM is purely optional prose composition, not the
  source of truth.
- **Same engine, swappable corpus**: `groundedrag` doesn't know it's Nahjul
  Balagha — `SOURCE_NAME` and the JSONL file are the only source-specific
  bits, which is how the companion `quran-rag` project reuses it.

## Limitations

- The shipped corpus is a 10-passage sample, not the full book — the
  project's central claim ("answers only from the book") isn't meaningfully
  testable at scale until a full translation is supplied.
- The relevance gate's threshold (`min_score = 0.05`) is a reasonable default,
  not a value calibrated against a labeled evaluation set.
- TF-IDF has no notion of synonyms or paraphrase — a query using different
  vocabulary than the source passage can miss a relevant citation.
- The FastAPI app has no auth or rate limiting, and CORS defaults to local
  dev origins only (see `ALLOWED_ORIGINS` above); it's built for local/demo
  use, not public deployment as-is.

## Roadmap

- Full-text corpus (or a fetch/convert script) in place of the sample.
- A small labeled eval set to calibrate the relevance-gate threshold.
- CI (lint + test) on push/PR.

## License

MIT (code). The Nahjul Balagha text/translation you supply is governed by its own terms.
