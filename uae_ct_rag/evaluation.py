"""Evaluation suites from the dissertation (Section 6.4).

* ``EVAL_QUESTIONS`` – 15 factual look-ups with a verifiable value. With an
  OpenAI key, a question passes if the expected value appears in the generated
  answer (the method reported in the dissertation: 15/15). Without a key, the
  same questions measure *retrieval*: does the value appear in the top-k
  passages handed to the model?
* ``SCENARIO_QUESTIONS`` – 12 realistic SME situations for qualitative review.
  They contain no interview content.
"""

from __future__ import annotations

import json
import time
from collections import defaultdict
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from .pipeline import ComplianceAssistant

EVAL_QUESTIONS = [
    {"id": "E01", "factor": "D2", "question": "What is the corporate tax rate on taxable income above AED 375,000?",
     "expected_keywords": ["9%", "nine percent"]},
    {"id": "E02", "factor": "D3", "question": "What is the penalty for failing to register for corporate tax on time?",
     "expected_keywords": ["10,000", "AED 10,000"]},
    {"id": "E03", "factor": "A1", "question": "How long must a taxable person keep records for corporate tax purposes?",
     "expected_keywords": ["seven", "7 years", "seven years"]},
    {"id": "E04", "factor": "D2", "question": "What is the revenue threshold for small business relief?",
     "expected_keywords": ["3,000,000", "3 million", "AED 3"]},
    {"id": "E05", "factor": "B3", "question": "What is the de minimis threshold for qualifying free zone person status?",
     "expected_keywords": ["5%", "5,000,000", "five percent"]},
    {"id": "E06", "factor": "D3", "question": "When must a corporate tax return be filed after the end of the tax period?",
     "expected_keywords": ["nine months", "9 months"]},
    {"id": "E07", "factor": "A2", "question": "What accounting standard can an SME with revenue below AED 50 million use?",
     "expected_keywords": ["IFRS for SMEs", "ifrs for sme"]},
    {"id": "E08", "factor": "D3", "question": "What is the monthly penalty for late filing of a corporate tax return?",
     "expected_keywords": ["500", "AED 500"]},
    {"id": "E09", "factor": "B1", "question": "What ownership percentage triggers the related party definition between two companies?",
     "expected_keywords": ["50%", "fifty percent"]},
    {"id": "E10", "factor": "A2", "question": "Which categories of taxable person must prepare audited financial statements?",
     "expected_keywords": ["50,000,000", "qualifying free zone", "50 million"]},
    {"id": "E11", "factor": "D3", "question": "What is the penalty rate on unpaid corporate tax?",
     "expected_keywords": ["14%", "fourteen percent"]},
    {"id": "E12", "factor": "D2", "question": "Until what date does the small business relief threshold apply?",
     "expected_keywords": ["2026", "31 December 2026"]},
    {"id": "E13", "factor": "B3", "question": "What happens to a qualifying free zone person that breaches the de minimis threshold?",
     "expected_keywords": ["five", "4", "four", "Tax Period"]},
    {"id": "E14", "factor": "A1", "question": "What is the penalty for failure to keep required records?",
     "expected_keywords": ["10,000", "AED 10,000"]},
    {"id": "E15", "factor": "B1", "question": "What is the transfer pricing documentation threshold for UAE companies?",
     "expected_keywords": ["200,000,000", "200 million", "AED 200"]},
]

SCENARIO_QUESTIONS = [
    {"id": "S01", "factor": "D3", "question": (
        "My company's trade licence was issued in August 2023 and I only found out last week — from my bank, not "
        "the FTA — that I should have registered for corporate tax already. What deadline did I miss, and what "
        "penalty am I now looking at?")},
    {"id": "S02", "factor": "A1", "question": (
        "We've been running our accounts as a simple spreadsheet — money in, money out, no categories — for years. "
        "Is that enough to file a corporate tax return, or do we need to redo our books, and what happens if our "
        "records aren't sufficient when the FTA asks?")},
    {"id": "S03", "factor": "B1", "question": (
        "I'm the owner-director of my company and I've been paying myself AED 800,000 a year, well above what a "
        "similar role would pay in the market. I also pay rent to a property I personally own, with no written "
        "lease. Are these payments deductible for corporate tax purposes?")},
    {"id": "S04", "factor": "B3", "question": (
        "My free zone company had total revenue of AED 12 million this year, and AED 800,000 of that came from "
        "selling directly to individual customers rather than businesses. Does that put my qualifying free zone "
        "status at risk, and what happens to my tax rate if it does?")},
    {"id": "S05", "factor": "D2", "question": (
        "I elected for small business relief this year and assumed that meant I didn't need to do anything else, "
        "so I didn't file a return. Was that the right call, and if not, what am I now exposed to?")},
    {"id": "S06", "factor": "D2", "question": (
        "My company's revenue jumped from AED 2 million to AED 4 million in the last year after we won two large "
        "contracts. Could that change which corporate tax reliefs or obligations apply to us, even though nothing "
        "else about how we operate has changed?")},
    {"id": "S07", "factor": "A2", "question": (
        "Our revenue is around AED 60 million. Do we need audited financial statements for corporate tax purposes, "
        "and does that requirement change if we're a qualifying free zone person instead of a mainland company?")},
    {"id": "S08", "factor": "B1", "question": (
        "I have a mainland trading company and a separate free zone company, both owned by me personally, and money "
        "moves between them informally with no loan agreements or interest charged. Does that create a transfer "
        "pricing problem even though both companies are based in the UAE?")},
    {"id": "S09", "factor": "D3", "question": (
        "I'm closing down my company and just want to walk away rather than formally deregister it. Is there a "
        "deadline for deregistering, and what happens if I skip it and outstanding filings are still pending?")},
    {"id": "S10", "factor": "A2", "question": (
        "My company has owned a piece of property since before corporate tax came into effect and it's gone up "
        "significantly in value. Is there anything I need to elect or notify in my first tax return to avoid being "
        "taxed on gains that built up before the tax period started?")},
    {"id": "S11", "factor": "D3", "question": (
        "After filing our return, we realised a mistake understated our taxable income and want to correct it "
        "ourselves before the FTA finds it. What process do we need to follow, and is there a penalty for the "
        "correction itself?")},
    {"id": "S12", "factor": "B1", "question": (
        "My UAE company had AED 220 million in revenue last year and does regular business with a related company "
        "overseas. Do we need to prepare formal transfer pricing documentation, and what does that actually "
        "involve?")},
]


def _contains_any(text: str, keywords: list[str]) -> bool:
    lowered = text.lower()
    return any(k.lower() in lowered for k in keywords)


def run_evaluation(assistant: ComplianceAssistant, offline: bool = False, out_dir: Path | None = None,
                   verbose: bool = True) -> dict:
    """Run the 15 factual look-ups. Returns a summary dict and writes JSON to ``out_dir``."""
    mode = "offline" if offline or not assistant.online else "llm"
    rows = []
    for q in EVAL_QUESTIONS:
        result = assistant.ask(q["question"], offline=(mode == "offline"))
        if mode == "llm":
            passed = _contains_any(result.answer, q["expected_keywords"])
        else:
            passed = _contains_any(" ".join(p.text for p in result.passages), q["expected_keywords"])
        rows.append({**q, "passed": passed, "answer": result.answer, "sources": result.sources,
                     "top_score": round(result.passages[0].score, 4) if result.passages else None})
        if verbose:
            print(f"[{q['id']}] {'PASS' if passed else 'FAIL'} | {q['factor']} | {q['question']}")
        if mode == "llm":
            time.sleep(0.3)

    by_factor: dict[str, dict[str, int]] = defaultdict(lambda: {"passed": 0, "total": 0})
    for r in rows:
        by_factor[r["factor"]]["total"] += 1
        by_factor[r["factor"]]["passed"] += int(r["passed"])

    passed = sum(r["passed"] for r in rows)
    summary = {
        "mode": mode,
        "metric": "expected value in generated answer" if mode == "llm"
                  else f"expected value in top-{assistant.settings.top_k} retrieved passages",
        "embedding_model": assistant.settings.embedding_model,
        "llm_model": assistant.settings.llm_model if mode == "llm" else None,
        "passed": passed,
        "total": len(rows),
        "by_factor": dict(sorted(by_factor.items())),
        "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "results": rows,
    }
    if verbose:
        print(f"\nRESULT ({summary['metric']}): {passed}/{len(rows)}")
        for code, c in summary["by_factor"].items():
            print(f"  {code}: {c['passed']}/{c['total']}")
    if out_dir:
        _write(out_dir / f"evaluation_{mode}.json", summary, verbose)
    return summary


def run_scenarios(assistant: ComplianceAssistant, offline: bool = False, out_dir: Path | None = None,
                  verbose: bool = True) -> list[dict]:
    mode = "offline" if offline or not assistant.online else "llm"
    rows = []
    for q in SCENARIO_QUESTIONS:
        result = assistant.ask(q["question"], offline=(mode == "offline"))
        rows.append({**q, "mode": mode, "answer": result.answer, "sources": result.sources,
                     "factors_tagged": result.factors, "passages": [asdict(p) for p in result.passages]})
        if verbose:
            print(f"\n[{q['id']}] Factor {q['factor']}\nQ: {q['question']}\nA: {result.answer}\n"
                  f"Sources: {', '.join(result.sources)}")
        if mode == "llm":
            time.sleep(0.3)
    if out_dir:
        _write(out_dir / f"scenarios_{mode}.json", rows, verbose)
    return rows


def _write(path: Path, data, verbose: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    if verbose:
        print(f"Saved: {path}")
