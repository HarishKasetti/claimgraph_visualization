from datetime import UTC, datetime, timedelta

import jwt
import pytest
from fastapi.testclient import TestClient
from pymongo.errors import DuplicateKeyError

from app.config import Settings
from app.db.mongo import get_db
from app.main import app


class Users:
    def __init__(self):
        self.items = []

    async def insert_one(self, user):
        if any(item["email"] == user["email"] for item in self.items):
            raise DuplicateKeyError("duplicate")
        self.items.append(user)

    async def find_one(self, query):
        return next((item for item in self.items if all(item.get(k) == v for k, v in query.items())), None)


@pytest.fixture
def client():
    class Database:
        users = Users()

    app.dependency_overrides[get_db] = lambda: Database()
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_register_login_and_me(client):
    credentials = {"email": "Test@example.com", "password": "a secure password"}
    registered = client.post("/api/v1/auth/register", json=credentials)
    assert registered.status_code == 201
    assert registered.json()["email"] == "test@example.com"
    assert "password_hash" not in registered.json()
    assert client.post("/api/v1/auth/register", json=credentials).status_code == 409
    assert client.post("/api/v1/auth/login", json={**credentials, "password": "wrong"}).status_code == 401
    token = client.post("/api/v1/auth/login", json=credentials).json()["access_token"]
    assert client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {token}"}).json() == registered.json()
    assert client.get("/api/v1/auth/me").status_code == 401
    assert client.get("/api/v1/auth/me", headers={"Authorization": "Bearer invalid"}).status_code == 401

    settings = Settings()
    expired = jwt.encode({"sub": registered.json()["id"], "exp": datetime.now(UTC) - timedelta(minutes=1)}, settings.jwt_secret, algorithm=settings.jwt_algorithm)
    assert client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {expired}"}).status_code == 401
