"""Inspect or remove superseded chunks left by interrupted Stage 4 runs."""

import argparse
import hashlib

from pymongo import MongoClient
from qdrant_client import QdrantClient, models

from app.config import Settings
from app.services.chunk import chunk_sections
from app.services.store import stable_id


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    settings = Settings()
    mongo = MongoClient(settings.mongo_url)
    qdrant = QdrantClient(url=settings.qdrant_url)
    try:
        db = mongo[settings.mongo_database]
        for source in db.sources.find({"ingestion_complete": True}):
            scope = {"source_id": source["_id"], "user_id": source["user_id"], "topic_id": source["topic_id"]}
            chunks = list(db.chunks.find(scope))
            method = source["parse_method"]
            keep = [c for c in chunks if c["parse_method"] == method]
            if method == "abstract" and len(keep) != source["chunk_count"]:
                sections = [{"text": source.get("abstract") or "", "section": "Abstract", "page": None, "parse_method": "abstract"}]
                current = chunk_sections(sections)
                ids = {stable_id(source["_id"], index, hashlib.sha256(chunk["text"].encode()).hexdigest()) for index, chunk in enumerate(current)}
                keep = [chunk for chunk in keep if chunk["_id"] in ids]
            if len(keep) != source["chunk_count"]:
                print(f"Cannot establish completed version for {source['title']}; skipped")
                continue
            keep_ids = {chunk["_id"] for chunk in keep}
            stale = [chunk["_id"] for chunk in chunks if chunk["_id"] not in keep_ids]
            if not stale:
                continue
            if db.evidence.count_documents({"user_id": source["user_id"], "chunk_id": {"$in": stale}}, limit=1):
                print(f"Evidence references superseded chunks for {source['title']}; skipped")
                continue
            print(f"{source['title']}: retain {len(keep)}, remove {len(stale)}")
            if args.apply:
                qdrant.delete(collection_name="chunks", points_selector=models.PointIdsList(points=stale), wait=True)
                db.chunks.delete_many({**scope, "_id": {"$in": stale}})
    finally:
        mongo.close()
        qdrant.close()


if __name__ == "__main__":
    main()
