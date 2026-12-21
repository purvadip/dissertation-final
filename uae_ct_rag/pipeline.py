"""High-level entry point: retrieve -> tag factors -> answer."""

from __future__ import annotations

from dataclasses import dataclass, field

from .config import Settings, openai_api_key
from .framework import LABELS, tag_factors
from .generate import extractive_answer, llm_answer
from .index import Passage, Retriever


@dataclass
class Answer:
    question: str
    answer: str
    mode: str                      # "llm" or "offline"
    passages: list[Passage]
    factors: list[str] = field(default_factory=list)

    @property
    def sources(self) -> list[str]:
        return sorted({p.source for p in self.passages})

    def factor_labels(self) -> list[str]:
        return [f"{code} {LABELS[code]}" for code in self.factors]


class ComplianceAssistant:
    def __init__(self, retriever: Retriever, settings: Settings | None = None, api_key: str | None = None):
        self.retriever = retriever
        self.settings = settings or Settings()
        self.api_key = api_key if api_key is not None else openai_api_key()

    @classmethod
    def create(cls, settings: Settings | None = None, verbose: bool = False, **kwargs) -> "ComplianceAssistant":
        settings = settings or Settings()
        return cls(Retriever.build(settings, verbose=verbose), settings, **kwargs)

    @property
    def online(self) -> bool:
        return bool(self.api_key)

    def ask(self, question: str, offline: bool = False, top_k: int | None = None) -> Answer:
        passages = self.retriever.search(question, top_k or self.settings.top_k)
        factors = tag_factors(p.text for p in passages)
        if self.online and not offline:
            text = llm_answer(question, passages, self.api_key, self.settings.llm_model)
            mode = "llm"
        else:
            text = extractive_answer(question, passages)
            mode = "offline"
        return Answer(question, text, mode, passages, factors)
