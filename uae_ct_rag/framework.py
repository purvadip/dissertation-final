"""The dissertation's compliance-risk framework and the factor tags used by the prototype.

Two things live here:

* ``FACTOR_TAGS`` – the A1–D3 codes the prototype attaches to retrieved
  passages (a transparent keyword heuristic, not a classifier).
* ``FRAMEWORK`` – the practitioner-derived framework from Section 6.3 of the
  report (Table 6 / Figure 7): factor, tier, severity class, indicators and
  statutory anchor. It is deliberately tiered rather than scored.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class FactorTag:
    code: str
    label: str
    patterns: tuple[str, ...]


# Word-boundary patterns. Article / decision numbers are matched as references
# ("article 56", "decision no. 75") rather than bare digits, which in the
# original prototype also matched years and page numbers.
FACTOR_TAGS: tuple[FactorTag, ...] = (
    FactorTag("A1", "Records and retention",
              (r"records?", r"bookkeeping", r"seven years", r"article 56")),
    FactorTag("A2", "Accounting standards and audit",
              (r"ifrs", r"accounting standards?", r"cash basis", r"accrual", r"audited financial statements",
               r"decision no\.? 114")),
    FactorTag("B1", "Related parties and transfer pricing",
              (r"arm'?s length", r"related part(?:y|ies)", r"connected persons?", r"transfer pricing",
               r"articles? 3[456]")),
    FactorTag("B2", "Corporate structure",
              (r"corporate structure", r"holding compan(?:y|ies)", r"subsidiar(?:y|ies)", r"tax group",
               r"qualifying group")),
    FactorTag("B3", "Free zone qualifying position",
              (r"qualifying income", r"free zone", r"de minimis", r"excluded activit(?:y|ies)",
               r"article 18", r"decision no\.? 265")),
    FactorTag("C1", "Finance function",
              (r"finance (?:function|team|staff)", r"bookkeeper", r"financial statements")),
    FactorTag("C2", "Tax adviser / agent",
              (r"tax agents?", r"advisers?", r"advisors?")),
    FactorTag("D1", "Sector and transaction profile",
              (r"sector", r"trading", r"manufacturing", r"services")),
    FactorTag("D2", "Thresholds and relief",
              (r"revenue", r"thresholds?", r"3,000,000", r"50,000,000", r"small business relief")),
    FactorTag("D3", "Deadlines and penalties",
              (r"penalt(?:y|ies)", r"late", r"violations?", r"decision no\.? 75")),
)

_COMPILED = {t.code: re.compile(r"\b(?:" + "|".join(t.patterns) + r")\b", re.IGNORECASE) for t in FACTOR_TAGS}
LABELS = {t.code: t.label for t in FACTOR_TAGS}


def tag_factors(texts: Iterable[str]) -> list[str]:
    """Return the factor codes whose patterns appear anywhere in ``texts``."""
    combined = " ".join(texts)
    return [code for code, pattern in _COMPILED.items() if pattern.search(combined)]


@dataclass(frozen=True)
class FrameworkFactor:
    factor: str
    tier: str           # "Core" (named by all three specifying participants) or "Supporting"
    severity: str       # "Recoverable", "Compounding" or "Irrecoverable"
    indicators: str
    anchor: str
    basis: str


FRAMEWORK: tuple[FrameworkFactor, ...] = (
    FrameworkFactor("Corporate structure complexity and related party exposure", "Core", "Compounding",
                    "Number of related entities; cross-border elements; intercompany loans, management charges "
                    "or rent between connected entities; undocumented owner drawings; whether any arm's length "
                    "analysis exists",
                    "Arts. 34–36; adjustment to arm's length result; CD 75 items 1, 11", "P1, P3, P4"),
    FrameworkFactor("Quality of financial records", "Core", "Recoverable",
                    "Recognised software and consistent chart of accounts; bank reconciliation; accounts prepared "
                    "to an accepted standard; audited or not; personal and business expenditure segregated",
                    "Arts. 20(1), 56; MD 82/2023; CD 75 items 1, 2, 9", "P1, P3, P4"),
    FrameworkFactor("Free zone status and qualifying income position", "Core", "Irrecoverable",
                    "Whether a qualifying income analysis has been performed and documented; proportion of revenue "
                    "from excluded activities; substance evidenced; audited accounts and TP compliance in place",
                    "Art. 18; CD 100/2023; MD 265/2023; loss of status for the period plus four further periods",
                    "P1, P3, P4"),
    FrameworkFactor("Sector and transaction profile", "Core", "Recoverable",
                    "Trading and distribution; cross-border transactions; cash volume; multiple currencies; "
                    "conversely, domestic invoiced services",
                    "No direct anchor; operates as a proxy for the factors above", "P1, P3, P4"),
    FrameworkFactor("Quality of tax adviser", "Core", "Compounding",
                    "Specialist CT adviser or FTA-registered agent versus a general accountant extending from "
                    "bookkeeping and VAT work",
                    "No provision conditions liability on adviser competence: the consequence of adviser error "
                    "falls on the taxpayer (Art. 60)", "P3, P4 (developed by P1)"),
    FrameworkFactor("Revenue trajectory", "Supporting", "Irrecoverable",
                    "Growth in the current or preceding period crossing a threshold without corresponding internal "
                    "change", "AED 375,000; AED 3m; AED 50m; AED 200m", "P1, P4"),
    FrameworkFactor("Dedicated finance resource", "Supporting", "Recoverable",
                    "Owner or part-time bookkeeper maintains the records; no staff with an accounting background",
                    "Art. 20(1)", "P1"),
    FrameworkFactor("Personal and business separation", "Supporting", "Recoverable",
                    "Personal expenditure coded to business accounts; a single current account",
                    "Arts. 28(1), 33(5)", "P1, P2"),
    FrameworkFactor("Small Business Relief misapprehension", "Supporting", "Compounding",
                    "Relief treated as exemption from filing rather than from tax",
                    "Art. 21; MD 73/2023; CD 75 item 7", "P1"),
)
