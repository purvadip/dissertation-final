import json

from uae_ct_rag.config import openai_api_key
from uae_ct_rag.evaluation import EVAL_QUESTIONS, run_evaluation
from uae_ct_rag.generate import build_user_message, extractive_answer
from uae_ct_rag.index import Passage


def test_retrieval_returns_ranked_cited_passages(assistant):
    passages = assistant.retriever.search("de minimis threshold qualifying free zone person", top_k=5)
    assert len(passages) == 5
    assert [p.score for p in passages] == sorted((p.score for p in passages), reverse=True)
    assert all(p.source.endswith(".txt") for p in passages)


def test_offline_answer_cites_sources(assistant):
    answer = assistant.ask("What is the penalty for late registration?")
    assert answer.mode == "offline"
    assert answer.sources and "—" in answer.answer


def test_extractive_answer_handles_no_match():
    text = extractive_answer("zzz", [Passage("a.txt", "Nothing relevant here at all, really.", 0, 0.1)])
    assert "No sentence" in text


def test_prompt_labels_every_source():
    msg = build_user_message("Q?", [Passage("a.txt", "x", 0, 1.0), Passage("b.txt", "y", 0, 0.5)])
    assert "[Source: a.txt]" in msg and "[Source: b.txt]" in msg


def test_placeholder_keys_are_ignored(monkeypatch):
    for value in ["", "YOUR API KEY", "your_api_key_here", "<key>"]:
        monkeypatch.setenv("OPENAI_API_KEY", value)
        assert openai_api_key() is None
    monkeypatch.setenv("OPENAI_API_KEY", "sk-proj-abc123")
    assert openai_api_key() == "sk-proj-abc123"


def test_offline_evaluation_writes_results(assistant, settings):
    summary = run_evaluation(assistant, offline=True, out_dir=settings.results_dir, verbose=False)
    assert summary["total"] == len(EVAL_QUESTIONS) == 15
    saved = json.loads((settings.results_dir / "evaluation_offline.json").read_text())
    assert saved["passed"] == summary["passed"]


def test_index_cache_is_reused(settings):
    from uae_ct_rag.index import Retriever, hashing_embedder

    Retriever.build(settings, embed=hashing_embedder())
    assert list(settings.cache_dir.glob("index-*.npy"))
