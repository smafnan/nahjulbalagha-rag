"""Tests for the grounded Nahjul Balagha RAG."""

from __future__ import annotations

from pathlib import Path

import pytest

from groundedrag import GroundedAnswerer, MockLLM, Retriever, load_corpus

DATA = Path(__file__).resolve().parents[1] / "data" / "nahjulbalagha_sample.jsonl"


@pytest.fixture(scope="module")
def passages():
    return load_corpus(DATA)


@pytest.fixture(scope="module")
def answerer(passages):
    return GroundedAnswerer(Retriever(passages), "Nahjul Balagha")


def test_corpus_loads(passages):
    assert len(passages) >= 10 and all(p.ref and p.text for p in passages)


def test_retrieves_relevant_saying(answerer):
    ans = answerer.ask("knowledge versus wealth")
    assert ans.found
    refs = [p.ref for p in ans.citations]
    assert "Saying 131" in refs or "Saying 113" in refs


def test_relevance_gate_declines_off_topic(answerer):
    ans = answerer.ask("how to deploy a docker container to kubernetes")
    assert not ans.found and "not" in ans.text.lower()


def test_answer_only_contains_book_text(answerer, passages):
    ans = answerer.ask("patience")
    assert ans.found
    corpus_texts = {p.text for p in passages}
    for cite in ans.citations:
        assert cite.text in corpus_texts and cite.text in ans.text


def test_compose_mode_grounding_prompt(answerer):
    def fn(system, user):
        assert "only from nahjul balagha" in system.lower()
        return "Grounded answer [Saying 131]."
    composed = GroundedAnswerer(answerer.retriever, "Nahjul Balagha", llm=MockLLM(fn))
    ans = composed.ask("knowledge", compose=True)
    assert ans.found and "[Saying 131]" in ans.text


def test_not_found_has_no_citations(answerer):
    ans = answerer.ask("zxqw nonsense")
    assert not ans.found and ans.citations == []
