# Nahjul Balagha RAG — Answers Only From the Book

> **Bonus project** (beyond the AI Engineer Roadmap).
> A retrieval system that answers questions **strictly and only from Nahjul
> Balagha**, returning citations (sermon / letter / saying number), and declines
> when a topic isn't in the text rather than guessing.

```bash
python -m venv .venv && source .venv/bin/activate   # Win: .\.venv\Scripts\activate
pip install -e ".[dev]"

python ask.py "What does it say about knowledge and wealth?"
#   [Saying 131] Knowledge is better than wealth. Knowledge guards you ...
#   Sources: Saying 131, Saying 113

# Compose a grounded prose answer (cites every passage) with an LLM:
pip install -e ".[anthropic]"
python ask.py "..." --provider anthropic --api-key sk-ant-... --compose

pytest -q   # 6 tests
```

## 🖥️ Web UI (React + Tailwind + FastAPI)

An elegant search interface ships with the project: a single search bar with
sample prompts, and refined cards showing the citation (Sermon / Letter / Saying),
the passage in a classical serif, and a relevance bar — with a graceful "not
addressed in the book" state when nothing matches.

```bash
pip install -e ".[web]"
uvicorn api:app --reload          # open http://localhost:8000

# (optional) rebuild / develop the frontend:
cd web && npm install && npm run build
```

The committed `web/dist` means `uvicorn api:app` works straight from a clone.

## How it stays faithful to the source

- **Default (no LLM)**: returns the relevant passages **verbatim** with their
  references — only the book's words.
- **Compose (optional LLM)**: a prose answer built strictly from the retrieved
  passages, under a grounding prompt that forbids outside knowledge and requires a
  citation per statement.
- **Relevance gate**: if nothing in the book is relevant, it says so — it never
  speaks beyond the text.

## Add the full text

Ships a small sample (`data/nahjulbalagha_sample.jsonl`) so it runs immediately.
Replace it with the full translation you trust — one JSON object per line:

```json
{"ref": "Sermon 1", "text": "Praise is due to Allah whose worth cannot be ..."}
```

Use any reference scheme you like in `ref` (Sermon / Letter / Saying numbers);
the system cites whatever you provide. No code changes needed.

## Layout

```
src/groundedrag/   # corpus loader, TF-IDF retriever + relevance gate, grounded answerer, providers
ask.py             # CLI
data/nahjulbalagha_sample.jsonl   # small placeholder — replace with full text
tests/             # 6 tests incl. grounding guarantees
```

This shares the same `groundedrag` engine as the companion Quran RAG — point it at
any single source text and it answers only from that source.

## License

MIT (code). The Nahjul Balagha text/translation you supply is governed by its own terms.
