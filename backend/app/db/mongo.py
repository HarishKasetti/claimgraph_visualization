from fastapi import Request
from motor.motor_asyncio import AsyncIOMotorClient

from app.config import Settings


async def initialize_mongo(app) -> None:
    settings = Settings()
    client = AsyncIOMotorClient(settings.mongo_url)
    try:
        db = client[settings.mongo_database]
        await db.users.create_index("email", unique=True)
    except BaseException:
        client.close()
        raise
    app.state.mongo_client = client
    app.state.db = db


def close_mongo(app) -> None:
    app.state.mongo_client.close()


def get_db(request: Request):
    return request.app.state.db
