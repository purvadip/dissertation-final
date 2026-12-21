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


def test_llm_mode_sends_grounded_prompt(assistant, monkeypatch):
    """The GPT path, with a fake OpenAI client (no network, no key)."""
    import sys
    import types

    calls = {}

    class FakeCompletions:
        def create(self, **kwargs):
            calls.update(kwargs)
            message = types.SimpleNamespace(content="AED 10,000 (Cabinet Decision No. 75 of 2023).")
            return types.SimpleNamespace(choices=[types.SimpleNamespace(message=message)])

    class FakeOpenAI:
        def __init__(self, api_key):
            calls["api_key"] = api_key
            self.chat = types.SimpleNamespace(completions=FakeCompletions())

    monkeypatch.setitem(sys.modules, "openai", types.SimpleNamespace(OpenAI=FakeOpenAI))
    monkeypatch.setattr(assistant, "api_key", "sk-test")

    answer = assistant.ask("What is the late registration penalty?")
    assert answer.mode == "llm" and "10,000" in answer.answer
    assert calls["api_key"] == "sk-test" and calls["temperature"] == 0
    assert calls["messages"][0]["content"].startswith("You are a UAE corporate tax compliance assistant")
    assert "[Source:" in calls["messages"][1]["content"]
