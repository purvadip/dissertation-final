# From Rulebook to Risk Signal

### A retrieval-augmented compliance assistant and practitioner-derived risk framework for UAE Corporate Tax

[![Live demo](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://uae-ct-compliance.streamlit.app/)
[![CI](https://github.com/purvadip/dissertation-final/actions/workflows/ci.yml/badge.svg)](https://github.com/purvadip/dissertation-final/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)
[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/purvadip/dissertation-final?quickstart=1)

MSc Business Analytics dissertation (BEMM828), University of Exeter Business School · [Read the report (PDF)](docs/BEMM828_Final_Report.pdf)

**▶ Try it live: [uae-ct-compliance.streamlit.app](https://uae-ct-compliance.streamlit.app/)**. No sign-up or install needed.

![Streamlit demo: a question answered from the legislation with cited sources and framework factors](docs/images/app-ask.png)

---

## The problem

In June 2023 the UAE began taxing corporate profits for the first time. Small and medium-sized businesses entered the regime with the thinnest compliance infrastructure, and the rules a single owner needs are spread across a Decree-Law, a dozen Cabinet, Ministerial and FTA Decisions and hundreds of pages of guidance. You cannot get the tax rate, a filing deadline or a single penalty amount from the main law alone.

Two questions follow, and this project answers both:

1. **Which SMEs are most exposed, and on what observable grounds?** The Federal Tax Authority publishes no audit outcome data, so a predictive model has nothing to train on. Instead the project draws risk factors from experienced practitioners and anchors each one to the statute.
2. **Can an adviser find the governing rule quickly and verifiably?** A retrieval-augmented generation (RAG) assistant answers questions **only** from the legislation and cites the source for every answer.

## Features

- **Grounded Q&A over 20 UAE CT instruments and FTA guides.** Answers are restricted to retrieved passages, and every passage is cited by source file with its similarity score.
- **A plain-English answer first, citations after.** With `ANTHROPIC_API_KEY` set, Claude Opus 5.6 gives a direct answer, then "What the law says" with every figure cited to its instrument and article, using only the retrieved passages. GPT-4o-mini, the model evaluated in the dissertation, remains available with `OPENAI_API_KEY`.
- **Works without any key.** A search-only mode quotes the best-matching sentences from the law and shows the full passages, so nothing is generated and nothing costs money.
- **Spending guards on the public demo.** AI answers are capped per visitor session and per day, and the app falls back to search-only mode if the API key's monthly spend limit is reached.
- **Compliance-risk framework tagging.** Retrieved passages are mapped to factor codes A1–D3, such as records, related parties and free zone status.
- **An interactive framework explorer.** A tier × severity matrix shows the nine practitioner-derived factors with their indicators and statutory anchors.
- **Built-in evaluation.** It includes 15 factual look-ups with verifiable answers and 12 realistic SME scenarios, and the results are saved as JSON.
- **Ethics by design.** Interview transcripts can never enter the corpus: the loader refuses any `Interview_*` file, and a test enforces it.
- **Engineering basics.** The index is cached on disk, configuration comes from environment variables, the code is a package with a CLI, there are 17 tests, and CI runs on Python 3.10 and 3.12.

## Quick start

**Option 1: the live demo.** Open [uae-ct-compliance.streamlit.app](https://uae-ct-compliance.streamlit.app/).

**Option 1b: your own copy in the browser.** Click **Open in GitHub Codespaces** above. The container installs dependencies, builds the index and opens the Streamlit app on port 8501.

**Option 2: locally (Python 3.10+).**

```bash
git clone https://github.com/purvadip/dissertation-final.git
cd dissertation-final
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Open http://localhost:8501. The first run downloads the 90 MB embedding model and embeds the corpus (about 30 seconds). Later runs load the cached index instantly.

On macOS or Linux, `make setup && make app` does the same in one command.

**Optional: AI answers.** Set a Claude API key before launching (or an OpenAI key to reproduce the dissertation's GPT runs):

```bash
export ANTHROPIC_API_KEY=sk-ant-...   # Windows PowerShell: $env:ANTHROPIC_API_KEY="sk-ant-..."
```

Get a key from the [Claude Console](https://platform.claude.com/). If both keys are set, Claude is used; `CTRAG_LLM_PROVIDER=openai` forces GPT.

### Command line

```bash
python -m uae_ct_rag ask "What is the penalty for failing to register for corporate tax on time?"
python -m uae_ct_rag chat           # interactive loop
python -m uae_ct_rag eval           # 15 factual look-ups -> results/evaluation_<mode>.json
python -m uae_ct_rag scenarios      # 12 SME scenarios   -> results/scenarios_<mode>.json
```

Add `--offline` to any command to skip the LLM even when a key is set.

## How it works

```mermaid
flowchart LR
    A["20 legislative instruments<br/>and FTA guides"] --> B["400-word chunks<br/>80-word overlap"]
    B --> C["all-MiniLM-L6-v2<br/>sentence embeddings"]
    C --> D[("FAISS index<br/>cosine similarity")]
    Q(["Question"]) --> D
    D --> E["Top-k passages<br/>with source + score"]
    E --> F["Claude Opus 5.6 (demo) / GPT-4o-mini (dissertation)<br/>answer only from passages"]
    E --> G["Offline mode<br/>cited extracts"]
    E --> H["Framework factor tags<br/>A1–D3"]
    X["Interview transcripts"] -. "never indexed,<br/>never sent to an API" .-x A
```

| Stage | Choice | Why |
| --- | --- | --- |
| Chunking | 400-word sliding window, 80-word overlap | The FTA documents are inconsistently formatted. The overlap keeps a rule or figure near a boundary retrievable. |
| Embedding | `sentence-transformers/all-MiniLM-L6-v2`, run locally | Fast and free, and no legislative text leaves the machine for indexing |
| Search | FAISS `IndexFlatIP` on L2-normalised vectors (cosine similarity) | Exact search is fine for about 1,000 chunks |
| Generation | Claude Opus 5.6 in the demo (adaptive thinking, medium effort); GPT-4o-mini at temperature 0 in the dissertation. Both are restricted to the passages and must cite them. | Every answer is traceable to a public instrument |
| Tagging | Transparent word-boundary keyword rules, A1–D3 | Explainable link to the framework. It is deliberately not a black-box classifier. |

## The compliance-risk framework

The research side of the project uses reflexive thematic analysis of four semi-structured interviews with UAE tax practitioners from two advisory firms (three senior practitioners and one junior associate). That produced **six themes** and **nine risk factors**, and each factor is anchored to the provision it engages.

![Framework explorer: tier by severity matrix](docs/images/app-framework.png)

The framework is **two-dimensional and deliberately unscored**:

- **Tier** (likelihood evidence). A factor is *Core* if all three practitioners who specified a framework named it, and *Supporting* if one or two did.
- **Severity** (consequence). *Recoverable* failures have a monetary fix. *Compounding* failures cost more depending on who finds them: voluntary disclosure costs 1% a month, but after an audit notice it is 15% plus 1% a month. *Irrecoverable* failures include losing Qualifying Free Zone Person status for five tax periods and missed first-return transitional elections.

Weights were rejected on purpose. Four interviews can't justify numeric weights, and one participant warned that scored frameworks give *"a score [that] feels precise but it's based on assumptions that may or may not hold."* Applied to three real cases, the framework shows why a single ranking misleads. A trading company with unusable records scores *worse on likelihood* but is *recoverable*. A free zone logistics firm that breached the de minimis test looks *better on likelihood* but is *irrecoverable*.

**Key finding:** much SME non-compliance comes from **capacity, not intent**: financial, human, informational and linguistic limits. A deterrence-only enforcement strategy reaches only part of the problem.

## Results

| Evaluation | Metric | Result |
| --- | --- | --- |
| Dissertation run, GPT-4o-mini (report §6.4) | Expected value appears in the generated answer, 15 factual look-ups across 6 factor groups | **15 / 15** |
| This repo, offline ([`results/evaluation_offline.json`](results/evaluation_offline.json)) | Expected value appears in the top-5 retrieved passages | **15 / 15** |
| 12 open-ended scenarios ([`results/scenarios_offline.json`](results/scenarios_offline.json)) | Qualitative review | Single-issue scenarios are retrieved correctly. Compound scenarios show the main failure mode. |

**Where the system fails, and why it matters.** Take a compound question: *"my licence was issued in August 2023, what deadline did I miss and what's the penalty?"* Retrieval returned passages that were topically related but **not the governing ones**: the deregistration penalty (AED 1,000 a month, capped at AED 10,000) instead of the AED 10,000 late-registration penalty. Retrieval makes an answer *checkable*, not *correct*. So the tool is positioned as an **adviser's lookup aid**, not a substitute for advice. Hybrid lexical and dense retrieval, re-ranking, and metadata filters by instrument type are the natural next steps.

## Repository layout

```
├── app.py                    Streamlit demo
├── uae_ct_rag/               Python package
│   ├── config.py             settings from environment variables
│   ├── corpus.py             loading (with interview exclusion) and chunking
│   ├── index.py              embeddings, cached FAISS index, retrieval
│   ├── framework.py          A1–D3 factor tags and the 9-factor framework
│   ├── generate.py           grounded LLM answers and offline extractive answers
│   ├── pipeline.py           retrieve → tag → answer
│   ├── evaluation.py         15 factual questions and 12 scenarios
│   └── cli.py                python -m uae_ct_rag ...
├── data/corpus/              20 UAE CT instruments and FTA guides (plain text)
├── results/                  saved evaluation outputs
├── tests/                    pytest suite (no model download needed)
├── docs/                     report (PDF) and screenshots
└── .devcontainer/            one-click GitHub Codespaces setup
```

## Configuration

| Variable | Default | Purpose |
| --- | --- | --- |
| `ANTHROPIC_API_KEY` | *(unset)* | Turns on Claude answers |
| `CLAUDE_MODEL` / `CLAUDE_EFFORT` | `claude-opus-5-6` / `medium` | Claude model and effort level |
| `OPENAI_API_KEY` / `OPENAI_MODEL` | *(unset)* / `gpt-4o-mini` | The dissertation's GPT path |
| `CTRAG_LLM_PROVIDER` | `auto` | `claude`, `openai`, or `auto` (Claude if its key is set). With no key, the app runs search-only. |
| `CTRAG_SESSION_LIMIT` / `CTRAG_DAILY_LIMIT` | `10` / `150` | Web app only: AI answers per visitor session and per day |
| `CTRAG_EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Any sentence-transformers model. `hashing` gives a dependency-free test embedder. |
| `CTRAG_TOP_K` / `CTRAG_CHUNK_SIZE` / `CTRAG_CHUNK_OVERLAP` | `5` / `400` / `80` | Retrieval parameters |

## Deploying a public demo

The live demo runs on [Streamlit Community Cloud](https://streamlit.io/cloud): choose **New app**, pick this repo and `app.py`, and deploy. Without a key it runs search-only.

To turn on AI answers for visitors, add the key under *App settings → Secrets*:

```toml
ANTHROPIC_API_KEY = "sk-ant-..."
```

Every visitor's question then spends your API credit, a few US cents per question on Claude Opus 5.6 (about 3,000 input tokens plus the model's thinking and answer). Use a key from a dedicated workspace in the Claude Console with a monthly spend limit set on that workspace; that limit is the real cap, and the app's per-session and per-day limits stop any one visitor using it up.

## Tech stack

Python · sentence-transformers · FAISS · Claude API · OpenAI API · Streamlit · NumPy · pytest · GitHub Actions

## Ethics and data

- Interview transcripts are **not** in this repository and were never indexed or sent to a third-party API, in line with the approved University of Exeter ethics protocol. The public copy of the report withholds the consent forms and identifying details.
- `data/corpus/` holds unofficial plain-text conversions of public Ministry of Finance and FTA publications. The Arabic originals govern.
- This is a research prototype, **not tax advice**. Always check answers against the cited instrument.

## Changes since submission

The code exactly as submitted is kept on the [`dissertation-submission`](https://github.com/purvadip/dissertation-final/tree/dissertation-submission) branch. Version 2.0 restructures it into a tested package with a CLI and web app, and makes these changes:

- The API key comes from the environment instead of source code. The original placeholder check could never trigger.
- An offline extractive mode was added.
- The live demo answers with Claude Opus 5.6, using a prompt that puts a plain-English answer first. The GPT-4o-mini path and its original prompt are unchanged.
- The index is cached on disk.
- Two byte-identical duplicate corpus files were removed, leaving 20 unique instruments instead of 22 files.
- Factor tagging now uses word boundaries and explicit article references. Previously, bare numbers like "18" or "56" also matched years and page numbers.
