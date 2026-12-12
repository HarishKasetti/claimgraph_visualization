"""Opt-in integration test against live local services and a temporary user/topic.

Run with CLAIMGRAPH_RUN_LIVE_UPLOAD_TEST=1. No existing user or topic is changed.
"""
import os
import uuid

import pytest
from bson import ObjectId
from fastapi.testclient import TestClient
from pymongo import MongoClient
from qdrant_client import QdrantClient, models

from app.config import Settings
from app.main import app
from app.topics import upload_path
from test_upload import real_pdf

pytestmark = pytest.mark.skipif(
    os.getenv("CLAIMGRAPH_RUN_LIVE_UPLOAD_TEST") != "1",
    reason="Set CLAIMGRAPH_RUN_LIVE_UPLOAD_TEST=1 for the isolated local integration test",
)


def test_live_upload_isolation_and_cleanup():
    settings = Settings()
    mongo = MongoClient(settings.mongo_url)
    qdrant = QdrantClient(url=settings.qdrant_url)
    users = []
    topic_id = None
    token_a = None
    with TestClient(app) as client:
        try:
            for _ in range(2):
                credentials = {"email": f"stage5b-{uuid.uuid4().hex}@example.com", "password": uuid.uuid4().hex}
                created = client.post("/api/v1/auth/register", json=credentials)
                assert created.status_code == 201, created.text
                users.append(created.json()["id"])
                login = client.post("/api/v1/auth/login", json=credentials)
                assert login.status_code == 200, login.text
                if token_a is None:
                    token_a = login.json()["access_token"]
                else:
                    token_b = login.json()["access_token"]
            headers_a = {"Authorization": f"Bearer {token_a}"}
            headers_b = {"Authorization": f"Bearer {token_b}"}
            created_topic = client.post("/api/v1/topics", headers=headers_a,
                                        json={"query": "Stage 5b live integration", "mode": "upload_only"})
            assert created_topic.status_code == 201, created_topic.text
            topic_id = created_topic.json()["id"]
            pdf = real_pdf()
            response = client.post(f"/api/v1/topics/{topic_id}/papers", headers=headers_a,
                                   files={"files": ("integration.pdf", pdf, "application/pdf")})
            assert response.status_code == 200, response.text
            paper_id = response.json()[0]["id"]
            mongo_db = mongo[settings.mongo_database]
            assert mongo_db.sources.count_documents({"user_id": users[0], "topic_id": topic_id}) == 1
            source = mongo_db.sources.find_one({"_id": paper_id, "user_id": users[0], "topic_id": topic_id})
            pdf_path = upload_path(settings, users[0], topic_id, source["file_hash"])
            assert pdf_path.is_file()
            assert mongo_db.chunks.count_documents({"user_id": users[0], "topic_id": topic_id}) > 0
            scope = models.Filter(must=[models.FieldCondition(key="user_id", match=models.MatchValue(value=users[0])),
                                        models.FieldCondition(key="topic_id", match=models.MatchValue(value=topic_id))])
            assert qdrant.count("chunks", count_filter=scope, exact=True).count > 0
            repeat = client.post(f"/api/v1/topics/{topic_id}/papers", headers=headers_a,
                                 files={"files": ("integration.pdf", pdf, "application/pdf")})
            assert repeat.status_code == 200 and repeat.json()[0]["duplicate"] is True
            assert mongo_db.sources.count_documents({"user_id": users[0], "topic_id": topic_id}) == 1
            assert client.get(f"/api/v1/topics/{topic_id}/papers/{paper_id}/file", headers=headers_a).content == pdf
            assert client.get(f"/api/v1/topics/{topic_id}/papers/{paper_id}/file", headers=headers_b).status_code == 404
            invalid = client.post(f"/api/v1/topics/{topic_id}/papers", headers=headers_a,
                                  files={"files": ("fake.pdf", b"not a PDF", "application/pdf")})
            assert invalid.status_code == 422
            deleted = client.delete(f"/api/v1/topics/{topic_id}", headers=headers_a)
            assert deleted.status_code == 204, deleted.text
            assert mongo_db.sources.count_documents({"user_id": users[0], "topic_id": topic_id}) == 0
            assert mongo_db.chunks.count_documents({"user_id": users[0], "topic_id": topic_id}) == 0
            assert qdrant.count("chunks", count_filter=scope, exact=True).count == 0
            assert not pdf_path.exists()
            topic_id = None
        finally:
            if topic_id and token_a:
                cleanup = client.delete(f"/api/v1/topics/{topic_id}", headers={"Authorization": f"Bearer {token_a}"})
                if cleanup.status_code != 204:
                    pytest.fail(f"Temporary topic cleanup failed; topic id: {topic_id}")
            for user_id in users:
                mongo[settings.mongo_database].users.delete_one({"_id": ObjectId(user_id), "user_id": user_id})
            qdrant.close()
            mongo.close()
