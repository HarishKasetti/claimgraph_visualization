from types import SimpleNamespace

import pytest

from app.services import ingest, retry
from app.services.retrieve import retrieve
from app.services.verdict import enough_relevant_evidence


@pytest.mark.asyncio
async def test_upload_only_retry_never_searches(monkeypatch):
    calls = []

    def reformulate(*args):
        calls.append("reformulate")
        return "query"

    async def fetch(*args, **kwargs):
        calls.append("fetch")

    monkeypatch.setattr(retry, "reformulate", reformulate)
    monkeypatch.setattr(ingest, "ingest_topic", fetch)
    assert not await retry.retry_search("upload_only", "claim", None, "u", "t", None, None, None)
    assert calls == []
    assert await retry.retry_search("search_only", "claim", None, "u", "t", None, None, None)
    assert calls == ["reformulate", "fetch"]


def test_minimum_counts_unique_chunks_and_distinct_papers():
    settings = SimpleNamespace(min_relevant_chunks=3, min_evidence_papers=2)
    item = lambda chunk, source: {"chunk": {"chunk_id": chunk, "source_id": source}}
    assert not enough_relevant_evidence([item("a", "one"), item("a", "one"), item("b", "two")], settings)
    assert not enough_relevant_evidence([item("a", "one"), item("b", "one"), item("c", "one")], settings)
    assert enough_relevant_evidence([item("a", "one"), item("b", "one"), item("c", "two")], settings)


def test_upload_only_filters_sources_before_vector_search(monkeypatch):
    monkeypatch.setattr("app.services.retrieve.validated_relevance_threshold", lambda settings: 0.0)
    class Sources:
        def find(self, query, projection):
            assert query["user_id"] == "alice"
            assert query["topic_id"] == "topic"
            assert query["$or"] == [{"source_type": "user_upload"}, {"also_user_supplied": True}]
            return [{"_id": "uploaded"}]

        def find_one(self, query):
            assert query["user_id"] == "alice"
            return {"_id": "uploaded"}

    class Chunks:
        def find_one(self, query):
            assert query["user_id"] == "alice"
            return {"source_id": "uploaded", "text": "testing claim topic"}

    class Qdrant:
        def query_points(self, **kwargs):
            filters = kwargs["query_filter"].must
            assert any(condition.key == "source_id" and condition.match.any == ["uploaded"] for condition in filters)
            return SimpleNamespace(points=[SimpleNamespace(payload={"chunk_id": "a"}, vector=[1.0])])

    settings = SimpleNamespace(retrieval_limit=10, relevance_threshold=0, min_claim_term_coverage=0)
    result = retrieve(Qdrant(), SimpleNamespace(sources=Sources(), chunks=Chunks()), "alice", "topic",
                      "testing claim topic", SimpleNamespace(embed=lambda texts: [[1.0]]),
                      SimpleNamespace(predict=lambda pairs: [1.0]), settings, "upload_only")
    assert len(result[1]) == 1
