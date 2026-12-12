import argparse
import asyncio

from bson import ObjectId
from motor.motor_asyncio import AsyncIOMotorClient
from qdrant_client import QdrantClient

from app.config import Settings
from app.services.embed import SpecterEmbedder
from app.services.ingest import ingest_topic
from app.services.store import stable_id


async def run(args):
    settings = Settings()
    mongo = AsyncIOMotorClient(settings.mongo_url)
    qdrant = QdrantClient(url=settings.qdrant_url)
    try:
        db = mongo[settings.mongo_database]
        if args.user_id:
            if not ObjectId.is_valid(args.user_id):
                raise ValueError("Invalid user ID")
            user = await db.users.find_one({"_id": ObjectId(args.user_id), "user_id": args.user_id})
            if not user:
                raise ValueError("User not found")
        else:
            users = await db.users.find({}, {"_id": 1}).limit(2).to_list(length=2)
            if len(users) != 1:
                raise ValueError("Specify --user-id when there is not exactly one registered user")
            args.user_id = str(users[0]["_id"])
        embedder = SpecterEmbedder(settings)
        counts = await ingest_topic(args.query, args.maximum, args.user_id, db, qdrant, embedder, settings)
        print(f"Topic ID: {stable_id(args.user_id, ' '.join(args.query.casefold().split()))}")
        print(f"Papers: {counts['papers']}; full text: {counts['full_text']}; abstract only: {counts['abstract_only']}; chunks stored: {counts['chunks']}; skipped: {counts['skipped']}")
    finally:
        mongo.close()
        qdrant.close()


def main():
    parser = argparse.ArgumentParser(description="Ingest research papers for a user")
    parser.add_argument("query")
    parser.add_argument("--max", type=int, default=10, dest="maximum")
    parser.add_argument("--user-id", help="Registered user's MongoDB ID; optional if exactly one user exists")
    args = parser.parse_args()
    if args.maximum < 1:
        parser.error("--max must be positive")
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
