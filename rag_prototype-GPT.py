"""
Project Title:
    UAE Corporate Tax Compliance RAG Prototype

Module:
    BEMM828 Dissertation - From Rulebook to Risk Signal

Description:
    This script builds a small Retrieval-Augmented Generation (RAG) tool for
    answering UAE Corporate Tax compliance questions. Instead of asking an
    LLM to answer from memory, the script first retrieves the most relevant
    passages from the UAE Corporate Tax legislative corpus, then asks
    ChatGPT to answer using only those retrieved passages. This keeps every
    answer traceable back to a real legal source, which matters for a
    compliance tool. Each answer is also mapped to one or more factors from
    the dissertation's compliance risk framework (A1-D3), so results can be
    linked back to the research questions.

Data Source:
    Publications/ folder - UAE Federal Decree-Law No. 47 of 2022 (Corporate
    Tax Law), related Cabinet Decisions and Ministerial Decisions, and FTA
    (Federal Tax Authority) guides and public clarifications. Interview
    transcripts collected for the dissertation are NOT part of this data
    source - see the note in the corpus loading section below.

Usage:
    python rag_prototype-GPT.py

    Then type a question at the prompt. Type 'quit' to exit.
    Type 'test' to run the built-in evaluation suite (factual lookups).
    Type 'scenarios' to run the realistic, situation-based questionnaire.

API Key:
    Set your own OpenAI API key in the OPENAI_API_KEY variable below before
    running. Do NOT paste keys into source code in production - this is a
    dissertation prototype, not a deployed application.

AI-Assistance Disclosure:
    Parts of this script were developed with AI assistance and reviewed and
    adapted by the author. See the dissertation's AI-use declaration for
    full details.
"""

import os
import re
import json
import time
from pathlib import Path

import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from openai import OpenAI

OPENAI_API_KEY = "YOUR API KEY"  # Replace with your own OpenAI API key

PUBLICATIONS_DIR = Path(__file__).parent / "Publications"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
CHUNK_SIZE = 400        # words per chunk
CHUNK_OVERLAP = 80      # word overlap between chunks, so a rule or figure
                        # sitting near a chunk boundary does not get cut in
                        # half and become unretrievable
TOP_K = 5               # number of chunks to retrieve per query
GPT_MODEL = "gpt-4o-mini"  # cost-effective model, sensible for a student API budget

# Framework factor tags - a simple keyword lookup used to label which
# compliance risk factor(s) a set of retrieved passages relates to. This is
# a lightweight heuristic, not a classifier - it just checks whether any of
# the listed keywords appear somewhere in the retrieved text.
FACTOR_KEYWORDS = {
    "A1": ["record", "records", "bookkeeping", "seven years", "56"],
    "A2": ["ifrs", "accounting standard", "cash basis", "accrual", "114"],
    "B1": ["arm's length", "related party", "connected person", "34", "35", "36"],
    "B2": ["corporate structure", "holding", "subsidiary", "group"],
    "B3": ["qualifying income", "free zone", "de minimis", "excluded activities",
           "qualifying free zone", "18", "265"],
    "C1": ["finance", "bookkeeper", "financial statements"],
    "C2": ["tax agent", "adviser", "registered"],
    "D1": ["sector", "trading", "manufacturing", "services"],
    "D2": ["revenue", "threshold", "3 million", "50 million", "small business relief"],
    "D3": ["penalty", "penalties", "late", "violation", "75"],
}

# =============================================================================
# CORPUS LOADING AND CHUNKING
# =============================================================================

def load_corpus(publications_dir: Path) -> list[dict]:
    """Load legislative/public-clarification .txt files from Publications/.

    Interview_*.txt files are explicitly excluded, even if a copy exists in
    this folder. This is a deliberate choice, not an oversight: per the
    dissertation's ethics approval, participant interview data must never be
    read into this pipeline, because anything loaded here can end up being
    sent to the OpenAI API later on.
    """
    legislation_documents = []

    for file_path in sorted(publications_dir.glob("*.txt")):
        if file_path.name.startswith("Interview_"):
            # Skip interview transcripts - see docstring above.
            continue

        document_text = file_path.read_text(encoding="utf-8", errors="ignore")

        # Tidy up line endings and collapse large gaps of blank lines. Some
        # of the FTA PDFs converted to .txt very unevenly, so this keeps the
        # chunking step (below) from producing chunks that are mostly
        # whitespace.
        document_text = re.sub(r'\r\n', '\n', document_text)
        document_text = re.sub(r'\n{3,}', '\n\n', document_text)

        legislation_documents.append({
            "source": file_path.name,
            "text": document_text,
        })

    print(f"Loaded {len(legislation_documents)} documents from corpus.")

    # Quick sanity checks on the loaded corpus, similar to what you would do
    # with df.head() / a null-check on a normal tabular dataset - here there
    # is no dataframe, so the equivalent is: preview the first document, and
    # flag any document that came back empty (which would usually mean a
    # broken or unreadable source file).
    if legislation_documents:
        first_document = legislation_documents[0]
        preview_text = first_document["text"][:150].replace("\n", " ")
        print(f"Preview of first document ({first_document['source']}): {preview_text}...")

    empty_document_count = 0
    for document in legislation_documents:
        if len(document["text"].strip()) == 0:
            empty_document_count += 1
    if empty_document_count > 0:
        print(f"WARNING: {empty_document_count} document(s) loaded with no text.")

    return legislation_documents


def chunk_document(document: dict, chunk_size: int, overlap: int) -> list[dict]:
    """Split a single document into overlapping word-level chunks.

    A sliding window is used instead of splitting on sentences/paragraphs
    because the FTA source documents are not consistently formatted, so a
    fixed word-count window is a simpler and more reliable way to keep
    chunk sizes roughly even across very different document lengths.
    """
    document_words = document["text"].split()
    document_chunks = []
    start_word_index = 0

    while start_word_index < len(document_words):
        end_word_index = min(start_word_index + chunk_size, len(document_words))
        chunk_text = " ".join(document_words[start_word_index:end_word_index])

        document_chunks.append({
            "source": document["source"],
            "text": chunk_text,
            "start_word": start_word_index,
        })

        if end_word_index == len(document_words):
            break

        # Move the window forward, but overlap it slightly with the
        # previous window (see CHUNK_OVERLAP comment in the config section).
        start_word_index += chunk_size - overlap

    return document_chunks


def build_corpus_chunks(legislation_documents: list[dict]) -> list[dict]:
    """Chunk every document in the corpus into a single flat list of chunks."""
    corpus_chunks = []

    for document in legislation_documents:
        document_chunks = chunk_document(document, CHUNK_SIZE, CHUNK_OVERLAP)
        corpus_chunks.extend(document_chunks)

    print(f"Built {len(corpus_chunks)} chunks from corpus.")

    # Sanity check the chunking step by previewing the first chunk and
    # printing the average chunk length in words - if chunking has gone
    # wrong (e.g. one giant chunk, or lots of near-empty chunks), this is
    # usually visible immediately from these two numbers.
    if corpus_chunks:
        first_chunk_preview = corpus_chunks[0]["text"][:150].replace("\n", " ")
        print(f"Preview of first chunk: {first_chunk_preview}...")

        total_words_in_chunks = 0
        for chunk in corpus_chunks:
            total_words_in_chunks += len(chunk["text"].split())
        average_words_per_chunk = total_words_in_chunks / len(corpus_chunks)
        print(f"Average chunk length: {average_words_per_chunk:.0f} words")

    return corpus_chunks


# =============================================================================
# EMBEDDING AND INDEX
# =============================================================================

def build_index(corpus_chunks: list[dict], embedding_model: SentenceTransformer):
    """Embed all chunks and build a FAISS index for similarity search."""
    print("Embedding corpus chunks (this takes ~30 seconds on first run)...")

    # Pull out just the chunk text, in the same order as corpus_chunks, so
    # the embeddings we get back line up with the chunk metadata by index.
    chunk_texts = []
    for chunk in corpus_chunks:
        chunk_texts.append(chunk["text"])

    chunk_embeddings = embedding_model.encode(
        chunk_texts, batch_size=64, show_progress_bar=True, convert_to_numpy=True
    )
    chunk_embeddings = chunk_embeddings.astype(np.float32)

    # Shape check - the equivalent of a df.info()/df.shape look at a
    # dataframe. Should be (number of chunks, embedding dimension).
    print(f"Embeddings array shape: {chunk_embeddings.shape}")

    # FAISS's IndexFlatIP measures similarity using plain inner product, not
    # cosine similarity. Normalising every vector to unit length first makes
    # the inner product mathematically equivalent to cosine similarity,
    # which is what we actually want for comparing a question to a passage.
    faiss.normalize_L2(chunk_embeddings)

    embedding_dimension = chunk_embeddings.shape[1]
    faiss_index = faiss.IndexFlatIP(embedding_dimension)
    faiss_index.add(chunk_embeddings)

    print(f"Index built: {faiss_index.ntotal} vectors, dimension {embedding_dimension}.")
    return faiss_index, chunk_embeddings


def retrieve(query: str, faiss_index, corpus_chunks: list[dict],
             embedding_model: SentenceTransformer, top_k: int) -> list[dict]:
    """Retrieve the top-k chunks most relevant to the query."""
    query_embedding = embedding_model.encode([query], convert_to_numpy=True).astype(np.float32)
    faiss.normalize_L2(query_embedding)

    similarity_scores, chunk_indices = faiss_index.search(query_embedding, top_k)

    retrieved_passages = []
    for score, chunk_index in zip(similarity_scores[0], chunk_indices[0]):
        if chunk_index < 0:
            # FAISS returns -1 for a slot when there simply aren't enough
            # vectors in the index to fill top_k results.
            continue
        matched_chunk = corpus_chunks[chunk_index].copy()
        matched_chunk["score"] = float(score)
        retrieved_passages.append(matched_chunk)

    return retrieved_passages


# =============================================================================
# FRAMEWORK FACTOR TAGGING
# =============================================================================

def tag_factors(retrieved_passages: list[dict]) -> list[str]:
    """Identify which compliance framework factors the retrieved passages relate to.

    This is a simple keyword match, not a real classifier - it is used to
    give a rough, explainable link between a question and the dissertation's
    A1-D3 framework, for reporting purposes.
    """
    combined_passage_text = ""
    for passage in retrieved_passages:
        combined_passage_text += passage["text"] + " "
    combined_passage_text = combined_passage_text.lower()

    matched_factors = []
    for factor_code, keywords in FACTOR_KEYWORDS.items():
        found_match = False
        for keyword in keywords:
            if keyword.lower() in combined_passage_text:
                found_match = True
                break
        if found_match:
            matched_factors.append(factor_code)

    return matched_factors


# =============================================================================
# ANSWER GENERATION
# =============================================================================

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


def generate_answer(query: str, retrieved_passages: list[dict],
                    openai_client: OpenAI) -> str:
    """Generate a grounded answer using ChatGPT, based only on the retrieved passages.

    Every passage is labelled with its source filename before being handed
    to the model. This is important for two reasons: it lets the model cite
    a specific document in its answer, and it lets us (the researcher) check
    afterwards that an answer is actually traceable back to a real FTA
    source rather than the model's general training knowledge.
    """
    labelled_passages = []
    for passage in retrieved_passages:
        labelled_passages.append(f"[Source: {passage['source']}]\n{passage['text']}")
    context_text = "\n\n---\n\n".join(labelled_passages)

    user_message = f"""Question: {query}

Relevant legislative passages:

{context_text}

Please answer the question based only on the passages above. Cite specific articles and
decision numbers where relevant."""

    response = openai_client.chat.completions.create(
        model=GPT_MODEL,
        max_tokens=600,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ]
    )
    return response.choices[0].message.content


# =============================================================================
# EVALUATION SUITE
# =============================================================================

EVAL_QUESTIONS = [
    {
        "id": "E01",
        "question": "What is the corporate tax rate on taxable income above AED 375,000?",
        "expected_keywords": ["9%", "nine percent"],
        "factor": "D2",
    },
    {
        "id": "E02",
        "question": "What is the penalty for failing to register for corporate tax on time?",
        "expected_keywords": ["10,000", "AED 10,000"],
        "factor": "D3",
    },
    {
        "id": "E03",
        "question": "How long must a taxable person keep records for corporate tax purposes?",
        "expected_keywords": ["seven", "7 years", "seven years"],
        "factor": "A1",
    },
    {
        "id": "E04",
        "question": "What is the revenue threshold for small business relief?",
        "expected_keywords": ["3,000,000", "3 million", "AED 3"],
        "factor": "D2",
    },
    {
        "id": "E05",
        "question": "What is the de minimis threshold for qualifying free zone person status?",
        "expected_keywords": ["5%", "5,000,000", "five percent"],
        "factor": "B3",
    },
    {
        "id": "E06",
        "question": "When must a corporate tax return be filed after the end of the tax period?",
        "expected_keywords": ["nine months", "9 months"],
        "factor": "D3",
    },
    {
        "id": "E07",
        "question": "What accounting standard can an SME with revenue below AED 50 million use?",
        "expected_keywords": ["IFRS for SMEs", "ifrs for sme"],
        "factor": "A2",
    },
    {
        "id": "E08",
        "question": "What is the monthly penalty for late filing of a corporate tax return?",
        "expected_keywords": ["500", "AED 500"],
        "factor": "D3",
    },
    {
        "id": "E09",
        "question": "What ownership percentage triggers the related party definition between two companies?",
        "expected_keywords": ["50%", "fifty percent"],
        "factor": "B1",
    },
    {
        "id": "E10",
        "question": "Which categories of taxable person must prepare audited financial statements?",
        "expected_keywords": ["50,000,000", "qualifying free zone", "50 million"],
        "factor": "A2",
    },
    {
        "id": "E11",
        "question": "What is the penalty rate on unpaid corporate tax?",
        "expected_keywords": ["14%", "fourteen percent"],
        "factor": "D3",
    },
    {
        "id": "E12",
        "question": "Until what date does the small business relief threshold apply?",
        "expected_keywords": ["2026", "31 December 2026"],
        "factor": "D2",
    },
    {
        "id": "E13",
        "question": "What happens to a qualifying free zone person that breaches the de minimis threshold?",
        "expected_keywords": ["five", "4", "four", "Tax Period"],
        "factor": "B3",
    },
    {
        "id": "E14",
        "question": "What is the penalty for failure to keep required records?",
        "expected_keywords": ["10,000", "AED 10,000"],
        "factor": "A1",
    },
    {
        "id": "E15",
        "question": "What is the transfer pricing documentation threshold for UAE companies?",
        "expected_keywords": ["200,000,000", "200 million", "AED 200"],
        "factor": "B1",
    },
]


def run_evaluation(faiss_index, corpus_chunks, embedding_model, openai_client):
    """Run the evaluation suite and report results.

    Each question has a small list of expected_keywords. This is a simple,
    reproducible way to flag whether an answer at least mentions the correct
    figure - it is not a substitute for reading the full answer, but it
    gives a quick pass/fail signal across all 15 questions.
    """
    print("\n" + "="*60)
    print("EVALUATION SUITE — 15 Questions")
    print("="*60)

    evaluation_results = []

    for eval_question in EVAL_QUESTIONS:
        retrieved_passages = retrieve(
            eval_question["question"], faiss_index, corpus_chunks, embedding_model, TOP_K
        )
        model_answer = generate_answer(eval_question["question"], retrieved_passages, openai_client)
        answer_lower = model_answer.lower()

        # Check whether any of the expected keywords appear in the answer.
        answer_passed = False
        for expected_keyword in eval_question["expected_keywords"]:
            if expected_keyword.lower() in answer_lower:
                answer_passed = True
                break

        evaluation_results.append({
            "id": eval_question["id"],
            "factor": eval_question["factor"],
            "passed": answer_passed,
            "question": eval_question["question"],
            "answer": model_answer,
        })

        pass_fail_label = "PASS" if answer_passed else "FAIL"
        print(f"\n[{eval_question['id']}] {pass_fail_label} | Factor {eval_question['factor']}")
        print(f"Q: {eval_question['question']}")
        print(f"A: {model_answer[:200]}{'...' if len(model_answer) > 200 else ''}")
        time.sleep(0.5)  # Rate limiting

    passed_count = 0
    for result in evaluation_results:
        if result["passed"]:
            passed_count += 1
    total_questions = len(evaluation_results)

    print("\n" + "="*60)
    print(f"RESULT: {passed_count}/{total_questions} correct ({passed_count/total_questions*100:.0f}%)")
    print("="*60)

    # Save full results so they can be reviewed/quoted later without having
    # to re-run the whole suite (and re-spend API credit).
    output_path = Path(__file__).parent / "evaluation_results.json"
    with open(output_path, "w") as results_file:
        json.dump(evaluation_results, results_file, indent=2)
    print(f"Full results saved to: {output_path}")

    # Break results down by framework factor, so pass rates can be reported
    # per factor (A1-D3) rather than just as one overall score.
    factor_results = {}
    for result in evaluation_results:
        factor_code = result["factor"]
        if factor_code not in factor_results:
            factor_results[factor_code] = {"pass": 0, "total": 0}
        factor_results[factor_code]["total"] += 1
        if result["passed"]:
            factor_results[factor_code]["pass"] += 1

    print("\nBy framework factor:")
    for factor_code, counts in sorted(factor_results.items()):
        print(f"  {factor_code}: {counts['pass']}/{counts['total']}")

    return passed_count, total_questions


# =============================================================================
# SCENARIO QUESTIONNAIRE (realistic, situation-based questions)
# =============================================================================
# Realistic SME situations framed as a business owner or junior consultant
# would actually ask them. Unlike EVAL_QUESTIONS, these are open-ended — there
# is no single expected keyword, so they are for qualitative review, not
# pass/fail scoring. Each still maps to a framework factor for traceability.
# These questions contain no interview transcript content; only legislation
# and public clarifications are retrieved and sent to the API.

SCENARIO_QUESTIONS = [
    {
        "id": "S01",
        "factor": "D3",
        "question": (
            "My company's trade licence was issued in August 2023 and I only found out "
            "last week — from my bank, not the FTA — that I should have registered for "
            "corporate tax already. What deadline did I miss, and what penalty am I now "
            "looking at?"
        ),
    },
    {
        "id": "S02",
        "factor": "A1",
        "question": (
            "We've been running our accounts as a simple spreadsheet — money in, money "
            "out, no categories — for years. Is that enough to file a corporate tax "
            "return, or do we need to redo our books, and what happens if our records "
            "aren't sufficient when the FTA asks?"
        ),
    },
    {
        "id": "S03",
        "factor": "B1",
        "question": (
            "I'm the owner-director of my company and I've been paying myself AED "
            "800,000 a year, well above what a similar role would pay in the market. "
            "I also pay rent to a property I personally own, with no written lease. Are "
            "these payments deductible for corporate tax purposes?"
        ),
    },
    {
        "id": "S04",
        "factor": "B3",
        "question": (
            "My free zone company had total revenue of AED 12 million this year, and "
            "AED 800,000 of that came from selling directly to individual customers "
            "rather than businesses. Does that put my qualifying free zone status at "
            "risk, and what happens to my tax rate if it does?"
        ),
    },
    {
        "id": "S05",
        "factor": "D2",
        "question": (
            "I elected for small business relief this year and assumed that meant I "
            "didn't need to do anything else, so I didn't file a return. Was that the "
            "right call, and if not, what am I now exposed to?"
        ),
    },
    {
        "id": "S06",
        "factor": "D2",
        "question": (
            "My company's revenue jumped from AED 2 million to AED 4 million in the "
            "last year after we won two large contracts. Could that change which "
            "corporate tax reliefs or obligations apply to us, even though nothing else "
            "about how we operate has changed?"
        ),
    },
    {
        "id": "S07",
        "factor": "A2",
        "question": (
            "Our revenue is around AED 60 million. Do we need audited financial "
            "statements for corporate tax purposes, and does that requirement change "
            "if we're a qualifying free zone person instead of a mainland company?"
        ),
    },
    {
        "id": "S08",
        "factor": "B1",
        "question": (
            "I have a mainland trading company and a separate free zone company, both "
            "owned by me personally, and money moves between them informally with no "
            "loan agreements or interest charged. Does that create a transfer pricing "
            "problem even though both companies are based in the UAE?"
        ),
    },
    {
        "id": "S09",
        "factor": "D3",
        "question": (
            "I'm closing down my company and just want to walk away rather than "
            "formally deregister it. Is there a deadline for deregistering, and what "
            "happens if I skip it and outstanding filings are still pending?"
        ),
    },
    {
        "id": "S10",
        "factor": "A2",
        "question": (
            "My company has owned a piece of property since before corporate tax came "
            "into effect and it's gone up significantly in value. Is there anything I "
            "need to elect or notify in my first tax return to avoid being taxed on "
            "gains that built up before the tax period started?"
        ),
    },
    {
        "id": "S11",
        "factor": "D3",
        "question": (
            "After filing our return, we realised a mistake understated our taxable "
            "income and want to correct it ourselves before the FTA finds it. What "
            "process do we need to follow, and is there a penalty for the correction "
            "itself?"
        ),
    },
    {
        "id": "S12",
        "factor": "B1",
        "question": (
            "My UAE company had AED 220 million in revenue last year and does regular "
            "business with a related company overseas. Do we need to prepare formal "
            "transfer pricing documentation, and what does that actually involve?"
        ),
    },
]


def run_scenarios(faiss_index, corpus_chunks, embedding_model, openai_client):
    """Run the realistic scenario questionnaire and print grounded answers.

    Open-ended by design — there is no keyword pass/fail check here, this is
    for reading the answers and checking they stay grounded in legislation.
    """
    print("\n" + "="*60)
    print("SCENARIO QUESTIONNAIRE — Realistic, Situation-Based Questions")
    print("="*60)

    scenario_results = []

    for scenario_question in SCENARIO_QUESTIONS:
        retrieved_passages = retrieve(
            scenario_question["question"], faiss_index, corpus_chunks, embedding_model, TOP_K
        )
        model_answer = generate_answer(scenario_question["question"], retrieved_passages, openai_client)

        # Build a de-duplicated, alphabetically sorted list of the source
        # documents behind this answer, so it is easy to see at a glance
        # which FTA documents were actually used.
        source_documents = []
        for passage in retrieved_passages:
            if passage["source"] not in source_documents:
                source_documents.append(passage["source"])
        source_documents.sort()

        scenario_results.append({
            "id": scenario_question["id"],
            "factor": scenario_question["factor"],
            "question": scenario_question["question"],
            "answer": model_answer,
            "sources": source_documents,
        })

        print(f"\n[{scenario_question['id']}] Factor {scenario_question['factor']}")
        print(f"Q: {scenario_question['question']}")
        print(f"A: {model_answer}")
        print(f"Sources: {', '.join(source_documents)}")
        time.sleep(0.5)  # Rate limiting

    output_path = Path(__file__).parent / "scenario_results.json"
    with open(output_path, "w") as results_file:
        json.dump(scenario_results, results_file, indent=2)
    print(f"\nFull results saved to: {output_path}")

    return scenario_results


# =============================================================================
# MAIN INTERFACE
# =============================================================================

def main():
    print("\n" + "="*60)
    print("UAE CT Compliance RAG Prototype")
    print("BEMM828 — From Rulebook to Risk Signal")
    print("="*60)

    if OPENAI_API_KEY == "YOUR_API_KEY_HERE":
        print("\nERROR: Please set your OpenAI API key in the script.")
        return

    # Load and index corpus (legislation and public clarifications only —
    # interview transcripts are excluded and never sent to the API)
    legislation_documents = load_corpus(PUBLICATIONS_DIR)
    if not legislation_documents:
        print(f"ERROR: No .txt files found in {PUBLICATIONS_DIR}")
        return

    corpus_chunks = build_corpus_chunks(legislation_documents)
    embedding_model = SentenceTransformer(EMBEDDING_MODEL)
    faiss_index, _ = build_index(corpus_chunks, embedding_model)
    openai_client = OpenAI(api_key=OPENAI_API_KEY)

    print("\nReady. Type a question, 'test' to run the evaluation suite,")
    print("'scenarios' to run the realistic scenario questionnaire, or 'quit' to exit.\n")

    while True:
        try:
            user_query = input("Question: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break

        if not user_query:
            continue
        if user_query.lower() == "quit":
            print("Exiting.")
            break
        if user_query.lower() == "test":
            run_evaluation(faiss_index, corpus_chunks, embedding_model, openai_client)
            continue
        if user_query.lower() == "scenarios":
            run_scenarios(faiss_index, corpus_chunks, embedding_model, openai_client)
            continue

        # Retrieve and answer a free-text question typed by the user.
        retrieved_passages = retrieve(user_query, faiss_index, corpus_chunks, embedding_model, TOP_K)
        matched_factors = tag_factors(retrieved_passages)
        model_answer = generate_answer(user_query, retrieved_passages, openai_client)

        # Build a de-duplicated list of source documents for this answer,
        # the same way run_scenarios does, so the printed sources are
        # readable rather than in arbitrary set order.
        source_documents = []
        for passage in retrieved_passages:
            if passage["source"] not in source_documents:
                source_documents.append(passage["source"])

        print(f"\nAnswer:\n{model_answer}")
        if matched_factors:
            print(f"\nFramework factors: {', '.join(matched_factors)}")
        print(f"\nSources: {', '.join(source_documents)}")
        print()


if __name__ == "__main__":
    main()
