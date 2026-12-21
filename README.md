# From Rulebook to Risk Signal

**A Qualitatively Driven Analytics Framework for Corporate Tax Compliance Risk Among UAE SMEs**

MSc Project, BEMM828, University of Exeter Business School.

The study asks which UAE SMEs are most exposed to Corporate Tax compliance risk, and on what observable grounds. It draws risk factors from semi-structured interviews with UAE tax practitioners (reflexive thematic analysis), anchors each factor in the legislation, and builds a small retrieval-augmented generation (RAG) prototype over the legislative corpus as an applied extension.

## Contents

| Path | What it is |
| --- | --- |
| `report/BEMM828_Final_Report_Second_Draft.docx` | Second draft of the final report |
| `rag_prototype-GPT.py` | RAG prototype: retrieves passages from the legislative corpus and asks an OpenAI model to answer from those passages only, tagging answers with framework factors A1–D3 |
| `Publications/` | The 22 legislative and FTA guidance texts the prototype indexes (Decree-Law 47 of 2022 as amended, Cabinet, Ministerial and FTA Decisions, FTA guides and public clarifications). These are unofficial plain-text conversions of publicly available Ministry of Finance / FTA publications; the Arabic texts govern. |
| `requirements.txt` | Python packages the prototype needs |

## Running the prototype

```bash
pip install -r requirements.txt
```

Set your OpenAI API key in `OPENAI_API_KEY` at the top of `rag_prototype-GPT.py` (do not commit a real key), then run:

```bash
python rag_prototype-GPT.py
```

At the prompt, type a question, `test` for the 15-question evaluation suite, `scenarios` for the 12 scenario questions, or `quit`. Results are written to `evaluation_results.json` and `scenario_results.json`.

## Interview data is not in this repository

The four practitioner interview transcripts are deliberately excluded. Under the approved ethics protocol, raw transcripts are not shared with third parties, and the prototype never reads or sends interview data to the external API (`load_corpus` skips any `Interview_*` file). `.gitignore` blocks transcript files from being committed.
