"""Streamlit demo: ``streamlit run app.py``."""

from __future__ import annotations

import datetime as dt
import json
import os
import threading

import streamlit as st

# Streamlit Community Cloud keeps keys in st.secrets; the package reads the
# environment, so copy the settings it knows about across before it loads.
_SETTING_NAMES = ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "CTRAG_LLM_PROVIDER", "CLAUDE_MODEL", "CLAUDE_EFFORT",
                  "OPENAI_MODEL", "CTRAG_SESSION_LIMIT", "CTRAG_DAILY_LIMIT")
try:
    for _name in _SETTING_NAMES:
        if _name in st.secrets and not os.environ.get(_name):
            os.environ[_name] = str(st.secrets[_name])
except Exception:  # no secrets file locally
    pass

from uae_ct_rag import ComplianceAssistant, Settings  # noqa: E402
from uae_ct_rag.config import REPO_ROOT  # noqa: E402
from uae_ct_rag.evaluation import EVAL_QUESTIONS, SCENARIO_QUESTIONS
from uae_ct_rag.framework import FRAMEWORK, LABELS

st.set_page_config(page_title="UAE CT Compliance RAG", page_icon="⚖️", layout="wide")

EXAMPLES = [
    "What is the penalty for failing to register for corporate tax on time?",
    "Are payments to an owner-director deductible if they are above market value?",
    "What happens to a qualifying free zone person that breaches the de minimis threshold?",
    "How long must a taxable person keep records for corporate tax purposes?",
    "Until what date does the small business relief threshold apply?",
]


MODEL_NAMES = {"claude-opus-5-6": "Claude Opus 5.6", "claude-sonnet-5-6": "Claude Sonnet 5.6",
               "claude-haiku-5-5": "Claude Haiku 5.5", "gpt-4o-mini": "GPT-4o-mini"}

# Spending guards for the public demo. The real cap is the monthly spend limit on
# the API key's workspace; these stop one visitor, or a bot, from using it all up.
SESSION_LIMIT = int(os.environ.get("CTRAG_SESSION_LIMIT", "10"))   # AI answers per browser session
DAILY_LIMIT = int(os.environ.get("CTRAG_DAILY_LIMIT", "150"))      # AI answers per day, all visitors


@st.cache_resource(show_spinner="Loading the legislative index (first run embeds the corpus, ~30s)…")
def load_assistant() -> ComplianceAssistant:
    return ComplianceAssistant.create(Settings())


@st.cache_resource
def daily_counter() -> dict:
    return {"date": dt.date.today(), "count": 0, "lock": threading.Lock()}


def take_ai_quota() -> str | None:
    """Count one AI answer. Returns a reason string if a limit has been reached."""
    if st.session_state.get("ai_answers", 0) >= SESSION_LIMIT:
        return f"You've used this session's {SESSION_LIMIT} AI answers."
    counter = daily_counter()
    with counter["lock"]:
        if counter["date"] != dt.date.today():
            counter["date"], counter["count"] = dt.date.today(), 0
        if counter["count"] >= DAILY_LIMIT:
            return "The demo has reached today's limit of AI answers."
        counter["count"] += 1
    st.session_state.ai_answers = st.session_state.get("ai_answers", 0) + 1
    return None


def describe_error(exc: Exception) -> str:
    """A short, visitor-facing reason for a failed AI answer."""
    try:
        import anthropic
    except ImportError:
        anthropic = None
    if anthropic is not None:
        if isinstance(exc, anthropic.EnforcedSpendLimitReachedError):
            return "The demo's monthly AI budget has been used up."
        if isinstance(exc, anthropic.AuthenticationError):
            return "The demo's API key was rejected."
        if isinstance(exc, anthropic.RateLimitError):
            return "The AI service is busy right now."
        if isinstance(exc, anthropic.APIStatusError):
            return f"The AI service returned an error ({exc.status_code})."
        if isinstance(exc, anthropic.APIConnectionError):
            return "The AI service could not be reached."
    return f"The AI answer failed ({type(exc).__name__})."


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Settings")
    assistant = load_assistant()
    model_name = MODEL_NAMES.get(assistant.model, assistant.model)
    use_llm = st.toggle(f"Write the answer with {model_name}" if assistant.online else "AI answers (no API key set)",
                        value=assistant.online, disabled=not assistant.online,
                        help="Off: no AI. The app only finds and quotes the most relevant passages.")
    top_k = st.slider("Passages to retrieve (top-k)", 3, 10, 5)
    if use_llm:
        st.caption(f"Mode: **AI answer ({model_name})**. Up to {SESSION_LIMIT} AI answers per session.")
    else:
        st.caption("Mode: **Search only (no AI)**")
    st.divider()
    st.markdown(
        "**From Rulebook to Risk Signal**  \nMSc Business Analytics dissertation, University of Exeter.  \n"
        "[Report (PDF)](https://github.com/purvadip/dissertation-final/blob/main/docs/BEMM828_Final_Report.pdf) · "
        "[Source](https://github.com/purvadip/dissertation-final)"
    )
    st.caption("Research prototype. Not tax advice: verify every answer against the cited instrument.")

st.title("⚖️ UAE Corporate Tax Compliance Assistant")
st.markdown(
    "Ask a question about UAE Corporate Tax. The app finds the governing rules across the Corporate Tax Law, "
    "Cabinet and Ministerial Decisions and FTA guides, then answers **only** from those passages, citing each one "
    "so you can check it. It is built for advisers and SME owners who need to find the right provision quickly; "
    "it is a research prototype, not tax advice."
)

tab_ask, tab_framework, tab_eval, tab_about = st.tabs(["🔎 Ask the legislation", "🧭 Risk framework",
                                                        "📊 Evaluation", "ℹ️ How it works"])

# ---------------------------------------------------------------- ask
with tab_ask:
    if "question" not in st.session_state:
        st.session_state.question = EXAMPLES[0]

    def set_question(text: str) -> None:
        st.session_state.question = text

    def load_scenario() -> None:
        choice = st.session_state.scenario
        if choice != "—":
            set_question(next(s["question"] for s in SCENARIO_QUESTIONS if choice.startswith(s["id"])))

    st.caption("Try an example:")
    cols = st.columns(len(EXAMPLES))
    for col, example in zip(cols, EXAMPLES):
        col.button(example, width="stretch", on_click=set_question, args=(example,))

    st.selectbox("…or load a realistic SME scenario",
                 ["—"] + [f"{s['id']}: {s['question'][:90]}…" for s in SCENARIO_QUESTIONS],
                 key="scenario", on_change=load_scenario)

    question = st.text_area("Your question", key="question", height=90)

    if st.button("Ask", type="primary") and question.strip():
        want_ai = use_llm
        if want_ai and (reason := take_ai_quota()):
            st.info(f"{reason} Showing search results instead.")
            want_ai = False
        with st.spinner("Searching the legislation and writing the answer…" if want_ai else "Searching the legislation…"):
            try:
                answer = assistant.ask(question.strip(), offline=not want_ai, top_k=top_k)
            except Exception as exc:  # API errors (budget, key, outage) must not break the demo
                st.warning(f"{describe_error(exc)} Showing search results instead.")
                answer = assistant.ask(question.strip(), offline=True, top_k=top_k)

        left, right = st.columns([3, 2])
        with left:
            if answer.mode == "llm":
                st.subheader("Answer")
                st.caption(f"Written by {MODEL_NAMES.get(answer.model, answer.model)} using only the passages "
                           "listed below. Check the cited provisions before relying on it.")
                st.markdown(answer.answer)
            else:
                st.subheader("Search results (no AI answer)")
                st.caption("The sentences from the legislation that best match your question. This mode finds where "
                           "the law covers your question; it does not interpret it. Open the passages below to read "
                           "the full context.")
                st.markdown(answer.answer.split("\n\n", 1)[-1])
        with right:
            st.subheader("Sources")
            for s in answer.sources:
                st.markdown(f"- {s}")
            if answer.factors:
                with st.expander("Related compliance-risk factors"):
                    st.caption("Risk factors from the dissertation's framework whose topics appear in these passages. "
                               "They show which compliance risks this rule relates to, not part of the answer. "
                               "See the Risk framework tab.")
                    st.markdown(" ".join(f"`{code}` {LABELS[code]}  \n" for code in answer.factors))

        st.subheader("Retrieved passages")
        for i, p in enumerate(answer.passages, 1):
            with st.expander(f"{i}. {p.source}  ·  cosine similarity {p.score:.3f}"):
                st.write(p.text)

# ---------------------------------------------------------------- framework
with tab_framework:
    st.markdown(
        "The compliance-risk framework derived from practitioner interviews (Section 6.3). It is **two-dimensional "
        "and deliberately unscored**: *tier* records how many of the three specifying practitioners named a factor "
        "(likelihood evidence); *severity* records whether a failure of the anchored obligation can be corrected."
    )
    severities = ["Recoverable", "Compounding", "Irrecoverable"]
    colours = {"Recoverable": "#e8f5e9", "Compounding": "#fff8e1", "Irrecoverable": "#ffebee"}
    header = st.columns([1, 2, 2, 2])
    header[0].markdown("**Tier \\ Severity**")
    for c, s in zip(header[1:], severities):
        c.markdown(f"**{s}**")
    for tier in ["Core", "Supporting"]:
        row = st.columns([1, 2, 2, 2])
        row[0].markdown(f"**{tier}**")
        for c, s in zip(row[1:], severities):
            names = [f.factor for f in FRAMEWORK if f.tier == tier and f.severity == s]
            c.markdown(
                f"<div style='background:{colours[s]};border-radius:8px;padding:10px;min-height:90px;color:#222'>"
                + "<br>".join(names or ["—"]) + "</div>", unsafe_allow_html=True)
    st.write("")
    st.dataframe(
        [{"Tier": f.tier, "Factor": f.factor, "Severity": f.severity, "Observable indicators": f.indicators,
          "Statutory anchor": f.anchor, "Practitioner basis": f.basis} for f in FRAMEWORK],
        width="stretch", hide_index=True)

# ---------------------------------------------------------------- evaluation
with tab_eval:
    st.markdown(
        "**Dissertation result (GPT-4o-mini):** the expected value appeared in the generated answer for **15/15** "
        "factual look-ups across six factor groups. Compound scenarios exposed the main failure mode: retrieved "
        "passages that are topically related but not the *governing* provision (e.g. a deregistration penalty "
        "returned for a late-registration question)."
    )
    path = REPO_ROOT / "results" / "evaluation_offline.json"
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
        st.metric(f"Offline retrieval check ({data['metric']})", f"{data['passed']}/{data['total']}")
        st.dataframe([{"ID": r["id"], "Factor": r["factor"], "Question": r["question"],
                       "Pass": "✅" if r["passed"] else "❌", "Top source": (r["sources"] or [""])[0]}
                      for r in data["results"]], width="stretch", hide_index=True)
    st.caption(f"{len(EVAL_QUESTIONS)} factual questions and {len(SCENARIO_QUESTIONS)} scenarios ship with the "
               "repo: `python -m uae_ct_rag eval` / `python -m uae_ct_rag scenarios`.")

# ---------------------------------------------------------------- about
with tab_about:
    st.markdown(
        """
**Pipeline:** 20 legislative instruments and FTA guides → 400-word chunks with 80-word overlap →
`all-MiniLM-L6-v2` sentence embeddings → FAISS cosine index → top-k retrieval → answer restricted to the
retrieved text (Claude Opus 5.6 in this demo; GPT-4o-mini, temperature 0, in the dissertation's evaluation) →
passages tagged with framework factors A1–D3.

**Why retrieval?** Every answer is traceable to a public instrument, which separates this from a general-purpose
chatbot. It does not make an answer *correct*: the dissertation found the prototype is defensible as an
adviser's lookup tool over a corpus that is slow to search, not as a substitute for advice.

**Ethics by design:** interview transcripts are never part of the corpus and are never sent to an external API.
The loader refuses any `Interview_*` file even if one is copied into the corpus folder.
"""
    )
