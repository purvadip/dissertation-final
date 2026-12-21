"""Streamlit demo: ``streamlit run app.py``."""

from __future__ import annotations

import json

import streamlit as st

from uae_ct_rag import ComplianceAssistant, Settings
from uae_ct_rag.config import REPO_ROOT, openai_api_key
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


@st.cache_resource(show_spinner="Loading the legislative index (first run embeds the corpus, ~30s)…")
def load_assistant() -> ComplianceAssistant:
    return ComplianceAssistant.create(Settings())


def secret_key() -> str | None:
    try:
        return st.secrets.get("OPENAI_API_KEY")  # Streamlit Community Cloud / .streamlit/secrets.toml
    except Exception:
        return None


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Settings")
    default_key = openai_api_key() or secret_key() or ""
    user_key = st.text_input("OpenAI API key (optional)", type="password",
                             help="Used only for this session to generate answers. Without a key the app runs "
                                  "offline: retrieval plus cited extracts, no LLM.")
    api_key = user_key.strip() or default_key or None
    use_llm = st.toggle("Generate answer with GPT", value=bool(api_key), disabled=not api_key)
    top_k = st.slider("Passages to retrieve (top-k)", 3, 10, 5)
    st.caption(f"Mode: **{'GPT (' + Settings().llm_model + ')' if use_llm else 'Offline extractive'}**")
    st.divider()
    st.markdown(
        "**From Rulebook to Risk Signal**  \nMSc Business Analytics dissertation, University of Exeter.  \n"
        "[Report (PDF)](https://github.com/purvadip/dissertation-final/blob/main/docs/BEMM828_Final_Report.pdf) · "
        "[Source](https://github.com/purvadip/dissertation-final)"
    )
    st.caption("Research prototype. Not tax advice: verify every answer against the cited instrument.")

st.title("⚖️ UAE Corporate Tax Compliance Assistant")
st.markdown(
    "Retrieval-augmented answers grounded **only** in UAE Corporate Tax legislation and FTA guidance, "
    "with every passage cited and mapped to the dissertation's compliance-risk factors."
)

tab_ask, tab_framework, tab_eval, tab_about = st.tabs(["🔎 Ask the legislation", "🧭 Risk framework",
                                                        "📊 Evaluation", "ℹ️ How it works"])

# ---------------------------------------------------------------- ask
with tab_ask:
    assistant = load_assistant()
    assistant.api_key = api_key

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
        with st.spinner("Retrieving and answering…"):
            try:
                answer = assistant.ask(question.strip(), offline=not use_llm, top_k=top_k)
            except Exception as exc:  # surface API errors (bad key, quota) without crashing the app
                st.error(f"Generation failed: {exc}. Falling back to offline mode.")
                answer = assistant.ask(question.strip(), offline=True, top_k=top_k)

        left, right = st.columns([3, 2])
        with left:
            st.subheader("Answer")
            st.markdown(answer.answer)
        with right:
            st.subheader("Framework factors")
            if answer.factors:
                st.markdown(" ".join(f"`{code}` {LABELS[code]}  \n" for code in answer.factors))
            else:
                st.caption("No factor keywords in the retrieved passages.")
            st.subheader("Sources")
            for s in answer.sources:
                st.markdown(f"- {s}")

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
retrieved text (GPT-4o-mini, temperature 0) → passages tagged with framework factors A1–D3.

**Why retrieval?** Every answer is traceable to a public instrument, which separates this from a general-purpose
chatbot. It does not make an answer *correct*: the dissertation found the prototype is defensible as an
adviser's lookup tool over a corpus that is slow to search, not as a substitute for advice.

**Ethics by design:** interview transcripts are never part of the corpus and are never sent to an external API.
The loader refuses any `Interview_*` file even if one is copied into the corpus folder.
"""
    )
