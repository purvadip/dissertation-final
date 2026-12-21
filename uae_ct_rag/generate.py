"""Answer generation: grounded LLM answers, or a key-free extractive answer."""

from __future__ import annotations

import re

from .index import Passage

SYSTEM_PROMPT = """You are a UAE corporate tax compliance assistant. Your role is to answer
questions about UAE corporate tax obligations for SMEs based ONLY on the legislative
passages provided to you.

Rules:
1. Answer only from the provided passages. Do not use general knowledge.
2. Always cite the specific law, article, or decision number when giving a figure or rule.
3. If the passages do not contain enough information to answer, say so clearly.
4. Keep answers concise and practical — the user is a business owner or tax practitioner.
5. If a penalty amount or threshold is mentioned, state it precisely with its source.
6. Do not speculate about FTA enforcement practice — only state what the law says."""


def build_user_message(question: str, passages: list[Passage]) -> str:
    # Each passage is labelled with its source file so the model can cite it
    # and a reader can trace the answer back to a real FTA instrument.
    context = "\n\n---\n\n".join(f"[Source: {p.source}]\n{p.text}" for p in passages)
    return (
        f"Question: {question}\n\nRelevant legislative passages:\n\n{context}\n\n"
        "Please answer the question based only on the passages above. Cite specific articles and "
        "decision numbers where relevant."
    )


def llm_answer(question: str, passages: list[Passage], api_key: str, model: str = "gpt-4o-mini") -> str:
    """Generate an answer with an OpenAI chat model, restricted to the retrieved passages."""
    from openai import OpenAI  # deferred so offline use and tests need no OpenAI install

    client = OpenAI(api_key=api_key)
    response = client.chat.completions.create(
        model=model,
        max_tokens=600,
        temperature=0,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_user_message(question, passages)},
        ],
    )
    return response.choices[0].message.content or ""


_STOPWORDS = set(
    """a an and are as at be been but by can do does for from has have how i if in is it its me my
    of on or our so that the their them then there these they this to under was we what when where
    which who will with would you your about any did should must need much many""".split()
)


def _terms(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9][a-z0-9,.%']*[a-z0-9%]|[a-z0-9]", text.lower()) if t not in _STOPWORDS}


def extractive_answer(question: str, passages: list[Passage], max_sentences: int = 3) -> str:
    """Key-free fallback: quote the sentences from the retrieved passages that best match the question.

    No text is generated, so nothing can be hallucinated; the trade-off is that
    the answer is a set of cited extracts rather than a synthesised reply.
    """
    query_terms = _terms(question)
    candidates: list[tuple[float, int, str, str]] = []
    for rank, passage in enumerate(passages):
        # Bilingual FTA clarifications interleave Arabic and English; keep the English.
        english = re.sub(r"[\u0600-\u06FF\u0750-\u077F\uFB50-\uFDFF\uFE70-\uFEFF]+[^A-Za-z]*", " ", passage.text)
        for sentence in re.split(r"(?<=[.;:])\s+(?=[A-Z(])", english):
            sentence = re.sub(r"\s+", " ", sentence).strip()
            if not 40 <= len(sentence) <= 600:
                continue
            overlap = len(query_terms & _terms(sentence))
            if overlap == 0:
                continue
            # Favour sentences that state an amount, rate or period: these are
            # usually the operative rule a compliance question is asking for.
            has_figure = bool(re.search(r"\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?%|\b(?:AED|months?|years?)\b", sentence))
            # Penalise page headers / running titles picked up from PDF conversion.
            is_header = bool(re.match(r"^\d+\s*/\s*\d+\b|^Corporate Tax Guide", sentence))
            score = overlap / (1 + len(sentence) / 400) + 1.0 * has_figure - 2.0 * is_header \
                + passage.score - 0.05 * rank
            candidates.append((score, rank, sentence, passage.source))

    if not candidates:
        return "No sentence in the retrieved passages matches this question closely. See the passages below."

    candidates.sort(key=lambda c: c[0], reverse=True)
    seen, lines = set(), []
    for _, _, sentence, source in candidates:
        if sentence in seen:
            continue
        seen.add(sentence)
        lines.append(f"> {sentence}\n> — *{source}*")
        if len(lines) == max_sentences:
            break
    return "Most relevant extracts from the legislation (offline mode, no LLM):\n\n" + "\n\n".join(lines)
