"""The source corpus: a list of cited passages.

Each passage is a unit of the book with a citation reference (e.g. a Quran verse
"2:255" or a Nahjul Balagha "Sermon 1"). The corpus is stored as JSON Lines so
it is easy to extend with the full text later — one passage per line:

    {"ref": "2:255", "text": "Allah - there is no deity except Him ..."}
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Passage:
    ref: str          # citation reference (verse, sermon, saying number...)
    text: str


def load_corpus(path: str | Path) -> list[Passage]:
    """Load passages from a JSON Lines file.

    Raises a ``ValueError`` naming the offending 1-based line number and the
    underlying problem if a line is malformed (bad JSON or missing "ref"/"text"
    keys) — this file is meant to be hand-edited, so a raw ``KeyError`` or
    ``JSONDecodeError`` pointing nowhere is not good enough.
    """
    passages: list[Passage] = []
    for lineno, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{lineno}: invalid JSON ({exc})") from exc
        try:
            passages.append(Passage(ref=str(row["ref"]), text=str(row["text"])))
        except KeyError as exc:
            raise ValueError(f"{path}:{lineno}: missing required key {exc}") from exc
    return passages
