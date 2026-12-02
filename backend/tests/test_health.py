from fastapi.testclient import TestClient

from app import main


def test_health_reports_each_service(monkeypatch):
    for key in (
        "MONGO_URL", "REDIS_URL", "QDRANT_URL", "GROBID_URL", "CELERY_BROKER_URL",
        "CELERY_RESULT_BACKEND", "JWT_SECRET", "LLM_BASE_URL", "LLM_MODEL",
    ):
        monkeypatch.setenv(key, "test")

    async def ok(*args):
        return None

    async def http(url, path, expected=None):
        if path == "/readyz":
            raise OSError("unavailable")

    monkeypatch.setattr(main, "check_mongo", ok)
    monkeypatch.setattr(main, "check_redis", ok)
    monkeypatch.setattr(main, "check_http", http)
    response = TestClient(main.app).get("/api/v1/health")
    assert response.status_code == 200
    assert response.json() == {
        "mongo": "ok", "redis": "ok", "qdrant": "error", "grobid": "ok"
    }
