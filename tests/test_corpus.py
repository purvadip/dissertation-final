import pytest

from uae_ct_rag.config import REPO_ROOT
from uae_ct_rag.corpus import Document, chunk_document, load_corpus


def test_corpus_loads_all_instruments():
    docs = load_corpus(REPO_ROOT / "data" / "corpus")
    assert len(docs) == 20
    assert all(d.text.strip() for d in docs)


def test_interview_files_are_never_loaded(tmp_path):
    (tmp_path / "Decree.txt").write_text("Article 1 applies.", encoding="utf-8")
    (tmp_path / "Interview_1_Participant.txt").write_text("confidential", encoding="utf-8")
    (tmp_path / "interview_2.txt").write_text("confidential", encoding="utf-8")
    assert [d.source for d in load_corpus(tmp_path)] == ["Decree.txt"]


def test_missing_corpus_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_corpus(tmp_path / "nope")


def test_chunks_overlap_and_cover_document():
    words = [f"w{i}" for i in range(1000)]
    chunks = chunk_document(Document("d.txt", " ".join(words)), chunk_size=400, overlap=80)
    assert [c.start_word for c in chunks] == [0, 320, 640]
    assert chunks[0].text.split()[-80:] == chunks[1].text.split()[:80]
    assert chunks[-1].text.split()[-1] == "w999"


def test_invalid_chunk_settings():
    with pytest.raises(ValueError):
        chunk_document(Document("d.txt", "a b c"), chunk_size=10, overlap=10)
