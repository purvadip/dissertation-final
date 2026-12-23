"""High-level entry point: retrieve -> tag factors -> answer."""

from __future__ import annotations

from dataclasses import dataclass, field

from .config import Settings, anthropic_api_key, openai_api_key
from .framework import LABELS, tag_factors
from .generate import claude_answer, extractive_answer, llm_answer
from .index import Passage, Retriever


@dataclass
class Answer:
    question: str
    answer: str
    mode: str                      # "llm" or "offline"
    model: str = ""                # the model that wrote the answer, when mode is "llm"
    passages: list[Passage] = field(default_factory=list)
    factors: list[str] = field(default_factory=list)

    @property
    def sources(self) -> list[str]:
        return sorted({p.source for p in self.passages})

    def factor_labels(self) -> list[str]:
        return [f"{code} {LABELS[code]}" for code in self.factors]


class ComplianceAssistant:
    def __init__(self, retriever: Retriever, settings: Settings | None = None, api_key: str | None = None,
                 provider: str | None = None):
        self.retriever = retriever
        self.settings = settings or Settings()
        provider = (provider or self.settings.llm_provider).lower()
        if provider == "auto":
            provider = "claude" if anthropic_api_key() else "openai"
        if provider not in ("claude", "openai"):
            raise ValueError(f"Unknown LLM provider {provider!r}: use 'claude', 'openai' or 'auto'.")
        self.provider = provider
        if api_key is None:
            api_key = anthropic_api_key() if provider == "claude" else openai_api_key()
        self.api_key = api_key

    @classmethod
    def create(cls, settings: Settings | None = None, verbose: bool = False, **kwargs) -> "ComplianceAssistant":
        settings = settings or Settings()
        return cls(Retriever.build(settings, verbose=verbose), settings, **kwargs)

    @property
    def online(self) -> bool:
        return bool(self.api_key)

    @property
    def model(self) -> str:
        return self.settings.claude_model if self.provider == "claude" else self.settings.llm_model

    def ask(self, question: str, offline: bool = False, top_k: int | None = None) -> Answer:
        passages = self.retriever.search(question, top_k or self.settings.top_k)
        factors = tag_factors(p.text for p in passages)
        if self.online and not offline:
            if self.provider == "claude":
                text = claude_answer(question, passages, self.api_key, self.settings.claude_model,
                                     self.settings.claude_effort)
            else:
                text = llm_answer(question, passages, self.api_key, self.settings.llm_model)
            return Answer(question, text, "llm", self.model, passages, factors)
        return Answer(question, extractive_answer(question, passages), "offline", "", passages, factors)
