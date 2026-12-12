"""Upload integration tests use real PDF bytes and fake external services."""
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app.auth import get_current_user
from app.db.mongo import get_db
from app.main import app
from app.services.parse import parse_pdfplumber


def real_pdf(text="Scientific evidence in this paper."):
    objects = [b"<< /Type /Catalog /Pages 2 0 R >>",
               b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
               b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 300] /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>",
               b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    content = b"BT /F1 12 Tf 30 200 Td (" + text.encode("ascii") + b") Tj ET"
    objects.append(b"<< /Length " + str(len(content)).encode() + b" >>\nstream\n" + content + b"\nendstream")
    data, offsets = bytearray(b"%PDF-1.4\n"), []
    for index, obj in enumerate(objects, 1):
        offsets.append(len(data))
        data.extend(f"{index} 0 obj\n".encode() + obj + b"\nendobj\n")
    xref = len(data)
    data.extend(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode())
    for offset in offsets:
        data.extend(f"{offset:010d} 00000 n \n".encode())
    data.extend(f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode())
    return bytes(data)


class Cursor:
    def __init__(self, rows):
        self.rows = rows

    async def to_list(self, length=None):
        return self.rows


class Collection:
    def __init__(self):
        self.rows = []

    async def insert_one(self, data):
        self.rows.append(data.copy())

    async def find_one(self, query):
        return next((row for row in self.rows if all(row.get(key) == value for key, value in query.items())), None)

    async def update_one(self, query, update, upsert=False):
        row = await self.find_one(query)
        if row is None and upsert:
            row = {**query, **update.get("$setOnInsert", {})}
            self.rows.append(row)
        if row is not None:
            row.update(update.get("$set", {}))

    def find(self, query):
        return Cursor([row for row in self.rows if all(row.get(k) == v for k, v in query.items())])

    async def delete_many(self, query):
        self.rows = [row for row in self.rows if not all(row.get(k) == v for k, v in query.items())]


@pytest.fixture
def context(monkeypatch, tmp_path):
    from app import topics

    class Database:
        def __init__(self):
            self.topics, self.sources, self.chunks = Collection(), Collection(), Collection()

    class Qdrant:
        def collection_exists(self, name):
            return True

        def upsert(self, **kwargs):
            pass

        def delete(self, **kwargs):
            pass

        def close(self):
            pass

    class Embedder:
        def embed(self, texts):
            return [[1.0, 0.0] for _ in texts]

    db = Database()
    settings = SimpleNamespace(upload_root=tmp_path, upload_max_files=20, upload_max_bytes=25 * 1024 * 1024,
                               grobid_url="http://unused", fetch_timeout_seconds=3, qdrant_url="http://unused")
    monkeypatch.setattr(topics, "Settings", lambda: settings)
    monkeypatch.setattr(topics, "get_ingest_resources", lambda: (Qdrant(), Embedder()))
    monkeypatch.setattr(topics, "QdrantClient", lambda **kwargs: Qdrant())

    async def parse(content, client, settings):
        return parse_pdfplumber(content)

    monkeypatch.setattr(topics, "parse_uploaded", parse)
    user = SimpleNamespace(id="user-a", email="a@example.com", created_at=datetime.now(UTC))
    app.dependency_overrides[get_db] = lambda: db
    app.dependency_overrides[get_current_user] = lambda: user
    yield SimpleNamespace(client=TestClient(app), db=db, user=user, root=tmp_path)
    app.dependency_overrides.clear()


def test_real_pdf_accepted_duplicate_and_other_user_denied(context):
    client = context.client
    topic = client.post("/api/v1/topics", json={"query": "paper topic", "mode": "upload_only"})
    assert topic.status_code == 201
    topic_id = topic.json()["id"]
    content = real_pdf()
    first = client.post(f"/api/v1/topics/{topic_id}/papers", files={"files": ("paper.pdf", content, "application/pdf")})
    assert first.status_code == 200, first.text
    assert first.json()[0]["metadata_confirmed"] is False
    second = client.post(f"/api/v1/topics/{topic_id}/papers", files={"files": ("paper.pdf", content, "application/pdf")})
    assert second.json()[0]["duplicate"] is True
    assert len(context.db.sources.rows) == 1
    assert len(context.db.chunks.rows) == 1
    paper_id = first.json()[0]["id"]
    assert client.get(f"/api/v1/topics/{topic_id}/papers/{paper_id}/file").content == content
    context.user.id = "user-b"
    assert client.get(f"/api/v1/topics/{topic_id}/papers/{paper_id}/file").status_code == 404
    assert client.delete(f"/api/v1/topics/{topic_id}").status_code == 404
    context.user.id = "user-a"
    assert client.delete(f"/api/v1/topics/{topic_id}").status_code == 204
    assert not list(context.root.rglob("*.pdf"))
    assert not context.db.topics.rows and not context.db.sources.rows and not context.db.chunks.rows


def test_non_pdf_rejected(context):
    client = context.client
    topic_id = client.post("/api/v1/topics", json={"query": "topic", "mode": "upload_only"}).json()["id"]
    response = client.post(f"/api/v1/topics/{topic_id}/papers", files={"files": ("fake.pdf", b"not a pdf", "application/pdf")})
    assert response.status_code == 422
    assert "signature" in response.json()["detail"]
    assert not context.db.sources.rows


@pytest.mark.asyncio
async def test_identifiers_must_match_the_resolved_paper(monkeypatch):
    from app import topics

    async def fetch(query, maximum, **kwargs):
        return [{"doi": "10.1234/example", "url": "https://arxiv.org/abs/2301.01234v1"}]

    monkeypatch.setattr(topics, "fetch_papers", fetch)
    assert (await topics.resolve_identifier("https://doi.org/10.1234/example", object()))["doi"] == "10.1234/example"
    assert (await topics.resolve_identifier("arXiv:2301.01234", object()))["doi"] == "10.1234/example"
    assert (await topics.resolve_identifier("arXiv:2301.01234V1", object()))["doi"] == "10.1234/example"
    with pytest.raises(topics.HTTPException):
        await topics.resolve_identifier("10.1234/other", object())


def test_metadata_correction_is_user_scoped(context):
    client = context.client
    topic_id = client.post("/api/v1/topics", json={"query": "topic", "mode": "upload_only"}).json()["id"]
    first = client.post(f"/api/v1/topics/{topic_id}/papers", files={"files": ("paper.pdf", real_pdf(), "application/pdf")})
    paper_id = first.json()[0]["id"]
    path = f"/api/v1/topics/{topic_id}/papers/{paper_id}"
    assert client.patch(path, json={"doi": "10.1234/example"}).json()["metadata_confirmed"] is False
    assert client.patch(path, json={"title": "Correct title", "doi": "10.1234/example"}).json()["metadata_confirmed"] is True
    assert client.patch(path, json={"title": "Revised title"}).json()["doi"] == "10.1234/example"
    context.user.id = "user-b"
    assert client.patch(path, json={"title": "Attacker", "doi": "10.1234/example"}).status_code == 404


def test_relative_storage_root_does_not_depend_on_working_directory(monkeypatch, tmp_path):
    from pathlib import Path

    from app.topics import upload_path

    settings = SimpleNamespace(upload_root=Path("uploads-test"))
    before = upload_path(settings, "user", "topic", "hash")
    monkeypatch.chdir(tmp_path)
    assert upload_path(settings, "user", "topic", "hash") == before


def test_pdf_for_existing_searched_doi_is_parsed_and_added_to_same_source(context):
    from app.services.store import stable_id

    client = context.client
    topic_id = client.post("/api/v1/topics", json={"query": "topic", "mode": "upload_plus_search"}).json()["id"]
    doi = "10.1234/example"
    source_id = stable_id(context.user.id, topic_id, doi)
    context.db.sources.rows.append({"_id": source_id, "user_id": context.user.id, "topic_id": topic_id,
                                    "title": "Searched paper", "doi": doi, "source_type": "crossref",
                                    "pub_status": "unknown", "ingestion_complete": True})
    pdf = real_pdf("Full text for DOI 10.1234/example")
    response = client.post(f"/api/v1/topics/{topic_id}/papers", files={"files": ("paper.pdf", pdf, "application/pdf")})
    assert response.status_code == 200, response.text
    assert response.json()[0]["duplicate"] is True
    assert len(context.db.sources.rows) == 1
    assert context.db.sources.rows[0]["source_type"] == "crossref"
    assert context.db.sources.rows[0]["also_user_supplied"] is True
    assert len(context.db.chunks.rows) == 1
    assert "Full text" in context.db.chunks.rows[0]["text"]
    assert client.get(f"/api/v1/topics/{topic_id}/papers/{source_id}/file").content == pdf
