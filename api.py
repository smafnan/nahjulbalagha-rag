"""FastAPI backend for the Nahjul Balagha RAG web UI.

Run:  uvicorn api:app --reload  →  http://localhost:8000
"""

from __future__ import annotations

import os
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from groundedrag import Retriever, load_corpus

ROOT = Path(__file__).resolve().parent
SOURCE_NAME = "Nahjul Balagha"

# Comma-separated list of allowed origins for the web UI, e.g.
# "https://example.com,https://staging.example.com". Defaults to the local
# dev origins (Vite dev server + the FastAPI app itself) so `uvicorn api:app`
# keeps working out of the box with no env set.
_DEFAULT_ORIGINS = "http://localhost:5173,http://localhost:8000"
ALLOWED_ORIGINS = [
    origin.strip()
    for origin in os.environ.get("ALLOWED_ORIGINS", _DEFAULT_ORIGINS).split(",")
    if origin.strip()
]

app = FastAPI(title="Nahjul Balagha RAG API", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=ALLOWED_ORIGINS, allow_methods=["*"],
                   allow_headers=["*"])

_passages = load_corpus(ROOT / "data" / "nahjulbalagha_sample.jsonl")
_retriever = Retriever(_passages)


class AskRequest(BaseModel):
    question: str
    k: int = 5


@app.get("/api/info")
def info():
    return {"source": SOURCE_NAME, "passages": len(_passages)}


@app.post("/api/ask")
def ask(req: AskRequest):
    hits = _retriever.search(req.question, top_k=req.k)
    return {
        "found": bool(hits),
        "source": SOURCE_NAME,
        "results": [
            {"ref": h.passage.ref, "text": h.passage.text, "score": round(h.score, 3)}
            for h in hits
        ],
    }


_dist = ROOT / "web" / "dist"
if _dist.exists():
    app.mount("/", StaticFiles(directory=str(_dist), html=True), name="web")
