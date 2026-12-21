import pytest

from uae_ct_rag import ComplianceAssistant, Settings
from uae_ct_rag.config import REPO_ROOT
from uae_ct_rag.index import Retriever, hashing_embedder


@pytest.fixture(scope="session")
def settings(tmp_path_factory):
    return Settings(corpus_dir=REPO_ROOT / "data" / "corpus", cache_dir=tmp_path_factory.mktemp("cache"),
                    embedding_model="hashing", results_dir=tmp_path_factory.mktemp("results"))


@pytest.fixture(scope="session")
def assistant(settings):
    # The hashing embedder keeps tests fast and offline (no model download).
    retriever = Retriever.build(settings, embed=hashing_embedder())
    return ComplianceAssistant(retriever, settings, api_key="")
