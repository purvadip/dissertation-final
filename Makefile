.PHONY: setup app demo eval test

setup:        ## create .venv and install everything
	python3 -m venv .venv && .venv/bin/pip install -U pip && .venv/bin/pip install -r requirements.txt pytest

app:          ## launch the Streamlit demo on http://localhost:8501
	.venv/bin/streamlit run app.py

demo:         ## one question from the command line
	.venv/bin/python -m uae_ct_rag ask "What is the penalty for failing to register for corporate tax on time?"

eval:         ## 15-question evaluation (LLM if OPENAI_API_KEY is set, retrieval check otherwise)
	.venv/bin/python -m uae_ct_rag eval

test:
	.venv/bin/python -m pytest
