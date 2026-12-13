import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from curriculum_agent.config import Settings  # noqa: E402
from curriculum_agent.retrieval import KnowledgeBase  # noqa: E402


@pytest.fixture
def settings(tmp_path):
    # Fully offline: hashed embeddings + lexical reranker, so tests need no downloads or API keys.
    s = Settings(llm_provider="offline", embedding_provider="fake", reranker="lexical")
    s.index_dir = tmp_path / "index"
    return s


@pytest.fixture
def kb(settings):
    return KnowledgeBase.from_directory(ROOT / "data" / "sample_docs", settings, use_cache=False)


@pytest.fixture
def riya():
    from curriculum_agent.schemas import LearnerProfile
    import json

    return LearnerProfile.model_validate(json.loads((ROOT / "data" / "profiles" / "beginner_riya.json").read_text()))
