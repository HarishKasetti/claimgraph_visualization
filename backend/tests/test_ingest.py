from types import SimpleNamespace

import httpx
import pytest

from app.services import ingest, parse


@pytest.mark.asyncio
async def test_grobid_failure_uses_pdfplumber(monkeypatch):
    def handler(request):
        if request.method == "GET":
            return httpx.Response(200, content=b"%PDF-example")
        return httpx.Response(503)

    monkeypatch.setattr(parse, "parse_pdfplumber", lambda pdf: [{"text": "PDF contents", "page": 1, "section": "Body", "parse_method": "pdfplumber"}])
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        sections = await parse.parse_paper({"pdf_url": "https://example.com/a.pdf"}, client, "https://grobid.test")
    assert sections[0]["parse_method"] == "pdfplumber"
    assert sections[0]["page"] == 1


class Collection:
    def __init__(self):
        self.items = {}

    async def update_one(self, query, update, upsert=False):
        key = query["_id"]
        self.items.setdefault(key, {"_id": key, **update.get("$setOnInsert", {})}).update(update.get("$set", {}))

    async def find_one(self, query):
        return next((item for item in self.items.values() if all(item.get(k) == v for k, v in query.items())), None)


class Qdrant:
    def __init__(self):
        self.points = {}
        self.exists = False

    def collection_exists(self, name):
        return self.exists

    def create_collection(self, **kwargs):
        self.exists = True

    def upsert(self, collection_name, points, wait):
        self.points.update({point.id: point for point in points})


@pytest.mark.asyncio
async def test_ingest_twice_is_idempotent(monkeypatch):
    async def fetch(*args, **kwargs):
        return [{"title": "Paper", "doi": "10.1/test", "pub_status": "unknown", "abstract": "example text"}]

    monkeypatch.setattr(ingest, "fetch_papers", fetch)
    db = SimpleNamespace(topics=Collection(), sources=Collection(), chunks=Collection())
    qdrant = Qdrant()
    embedder = SimpleNamespace(embed=lambda texts: [[0.5, 0.5] for _ in texts])
    settings = SimpleNamespace(fetch_timeout_seconds=3, grobid_url="http://grobid.test")
    for _ in range(2):
        result = await ingest.ingest_topic("topic", 10, "user-1", db, qdrant, embedder, settings)
        assert result["chunks"] == 1
    assert len(qdrant.points) == 1
    assert len(db.chunks.items) == 1
    assert next(iter(db.chunks.items.values()))["user_id"] == "user-1"


@pytest.mark.asyncio
async def test_repeat_reuses_completed_chunks_when_parser_changes(monkeypatch):
    async def fetch(*args, **kwargs):
        return [{"title": "Paper", "doi": "10.1/test", "pub_status": "unknown"}]

    methods = iter(["grobid", "pdfplumber"])

    async def parse_paper(*args):
        method = next(methods)
        return [{"text": method + " contents", "page": 1, "section": "Body", "parse_method": method}]

    monkeypatch.setattr(ingest, "fetch_papers", fetch)
    monkeypatch.setattr(ingest, "parse_paper", parse_paper)
    db = SimpleNamespace(topics=Collection(), sources=Collection(), chunks=Collection())
    qdrant = Qdrant()
    embedder = SimpleNamespace(embed=lambda texts: [[0.5, 0.5] for _ in texts])
    settings = SimpleNamespace(fetch_timeout_seconds=3, grobid_url="http://grobid.test")
    for _ in range(2):
        await ingest.ingest_topic("topic", 10, "user-1", db, qdrant, embedder, settings)
    assert len(qdrant.points) == 1
    assert next(methods) == "pdfplumber"
