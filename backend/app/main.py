import asyncio
from collections.abc import Awaitable, Callable
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI
from motor.motor_asyncio import AsyncIOMotorClient
from redis.asyncio import Redis

from app.auth import router as auth_router
from app.config import Settings
from app.db.mongo import close_mongo, initialize_mongo
from app.topics import router as topics_router


@asynccontextmanager
async def lifespan(app: FastAPI):
    await initialize_mongo(app)
    try:
        yield
    finally:
        close_mongo(app)


app = FastAPI(lifespan=lifespan)
app.include_router(auth_router)
app.include_router(topics_router)


async def check_mongo(url: str) -> None:
    client = AsyncIOMotorClient(url, serverSelectionTimeoutMS=3000)
    try:
        await client.admin.command("ping")
    finally:
        client.close()


async def check_redis(url: str) -> None:
    client = Redis.from_url(url, socket_connect_timeout=3, socket_timeout=3)
    try:
        await client.ping()
    finally:
        await client.aclose()


async def check_http(url: str, path: str, expected: str | None = None) -> None:
    async with httpx.AsyncClient(timeout=3) as client:
        response = await client.get(f"{url.rstrip('/')}{path}")
        response.raise_for_status()
        if expected is not None and response.text.strip().lower() != expected:
            raise ValueError("Unexpected health response")


async def status(check: Callable[[], Awaitable[None]]) -> str:
    try:
        await asyncio.wait_for(check(), timeout=5)
    except Exception:  # noqa: BLE001 - report unexpected service failures as unhealthy
        return "error"
    return "ok"


@app.get("/api/v1/health")
async def health() -> dict[str, str]:
    settings = Settings()
    checks = {
        "mongo": lambda: check_mongo(settings.mongo_url),
        "redis": lambda: check_redis(settings.redis_url),
        "qdrant": lambda: check_http(settings.qdrant_url, "/readyz"),
        "grobid": lambda: check_http(settings.grobid_url, "/api/isalive", "true"),
    }
    results = await asyncio.gather(*(status(check) for check in checks.values()))
    return dict(zip(checks, results))
