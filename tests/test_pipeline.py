import json

import pytest

from uae_ct_rag import ComplianceAssistant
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


class _FakeClaude:
    """Stands in for anthropic.Anthropic: records the request, returns a canned reply."""

    def __init__(self, stop_reason="end_turn", text="You lose Small Business Relief (Ministerial Decision No. 73 of 2023)."):
        import types

        self.calls = {}
        outer = self

        def create(**kwargs):
            outer.calls.update(kwargs)
            content = [types.SimpleNamespace(type="thinking", thinking=""),
                       types.SimpleNamespace(type="text", text=text)]
            return types.SimpleNamespace(stop_reason=stop_reason, content=content)

        self.beta = types.SimpleNamespace(messages=types.SimpleNamespace(create=create))


def test_claude_answer_sends_grounded_request():
    from uae_ct_rag.generate import CLAUDE_SYSTEM_PROMPT, claude_answer
    from uae_ct_rag.index import Passage

    fake = _FakeClaude()
    passages = [Passage(text="Revenue must not exceed AED 3,000,000.", source="CTGSBR-Small-Business-Relief-Guide.txt",
                        start_word=0, score=0.6)]
    text = claude_answer("Revenue rose to AED 4m. Does SBR still apply?", passages, "key", client=fake)
    assert text.startswith("You lose Small Business Relief")  # thinking block skipped, text kept
    sent = fake.calls
    assert sent["model"] == "claude-opus-5-6" and sent["system"] == CLAUDE_SYSTEM_PROMPT
    assert sent["output_config"] == {"effort": "medium"} and sent["fallbacks"] == "default"
    assert "[Source: CTGSBR-Small-Business-Relief-Guide.txt]" in sent["messages"][0]["content"]
    assert "temperature" not in sent  # sampling parameters are rejected by current Claude models


def test_claude_refusal_and_truncation_are_explained():
    from uae_ct_rag.generate import claude_answer

    assert "declined" in claude_answer("q", [], "key", client=_FakeClaude(stop_reason="refusal"))
    assert "cut short" in claude_answer("q", [], "key", client=_FakeClaude(stop_reason="max_tokens"))


def test_provider_selection(settings, monkeypatch):
    from uae_ct_rag.index import Retriever, hashing_embedder

    retriever = Retriever.build(settings, embed=hashing_embedder())
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    claude = ComplianceAssistant(retriever, settings)
    assert claude.provider == "claude" and claude.online and claude.model == "claude-opus-5-6"
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-proj-abc123")
    gpt = ComplianceAssistant(retriever, settings)
    assert gpt.provider == "openai" and gpt.model == "gpt-4o-mini"
    with pytest.raises(ValueError):
        ComplianceAssistant(retriever, settings, provider="gemini")
