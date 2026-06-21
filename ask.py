"""Ask a question answered ONLY from Nahjul Balagha.

    python ask.py "What does it say about knowledge and wealth?"
    python ask.py "..." --provider anthropic --api-key sk-ant-... --compose

Loads data/nahjulbalagha_sample.jsonl by default. Replace it with the full text
you trust (one JSON object per line: {"ref": "Sermon 1", "text": "..."}).
"""

from __future__ import annotations

import argparse
import os

from src.groundedrag import GroundedAnswerer, Retriever, get_llm, load_corpus

SOURCE_NAME = "Nahjul Balagha"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Ask Nahjul Balagha (grounded RAG).")
    p.add_argument("question")
    p.add_argument("--data", default="data/nahjulbalagha_sample.jsonl")
    p.add_argument("--provider", default="mock", choices=["mock", "anthropic"])
    p.add_argument("--api-key", default=None)
    p.add_argument("--compose", action="store_true")
    p.add_argument("-k", type=int, default=5)
    args = p.parse_args(argv)

    passages = load_corpus(args.data)
    answerer = GroundedAnswerer(
        Retriever(passages), SOURCE_NAME,
        llm=get_llm(args.provider,
                    api_key=args.api_key or os.environ.get("ANTHROPIC_API_KEY")),
    )
    ans = answerer.ask(args.question, top_k=args.k, compose=args.compose)
    print(ans.text)
    if ans.found:
        print("\nSources:", ", ".join(p.ref for p in ans.citations))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
