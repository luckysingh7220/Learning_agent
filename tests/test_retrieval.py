from curriculum_agent.ingestion import split_documents
from curriculum_agent.retrieval import LexicalReranker, tokenize
from langchain_core.documents import Document


def test_chunks_have_ids_and_sources(kb):
    assert kb.stats()["chunks"] > 10
    assert all(c.metadata["chunk_id"].startswith(c.metadata["source"]) for c in kb.chunks)


def test_hybrid_search_finds_the_right_document(kb):
    hits = kb.search("learning rate in gradient descent", k=3)
    assert hits[0].doc.metadata["source"] == "02_linear_regression.md"
    assert all(h.rrf_score > 0 for h in hits)
    assert hits[0].rerank_score >= hits[-1].rerank_score


def test_keyword_search_contributes(kb):
    hits = kb.search("precision recall F1 confusion matrix", k=3)
    assert any(h.bm25_rank is not None for h in hits)
    assert hits[0].doc.metadata["source"] == "03_classification_logistic.md"


def test_lexical_reranker_prefers_overlap():
    docs = [Document(page_content="bananas are yellow"), Document(page_content="dropout regularises neural networks")]
    scores = LexicalReranker().score("dropout regularisation networks", docs)
    assert scores[1] > scores[0]


def test_splitter_deduplicates(settings):
    docs = [Document(page_content="same text " * 5, metadata={"source": "a"})] * 2
    assert len(split_documents(docs, settings)) == 1


def test_tokenize_drops_stopwords():
    assert tokenize("What is the Learning Rate?") == ["learning", "rate"]
