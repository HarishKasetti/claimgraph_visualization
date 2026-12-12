import hashlib
import uuid
from datetime import UTC, datetime

from qdrant_client import models


def stable_id(*parts):
    return str(uuid.uuid5(uuid.NAMESPACE_URL, "\x1f".join(str(part) for part in parts)))


def paper_source_id(user_id, topic_id, paper):
    return stable_id(user_id, topic_id, paper.get("doi") or paper.get("url") or paper["title"].casefold())


async def store_paper(db, qdrant, user_id, topic_id, paper, chunks, vectors, *, source_id=None):
    if len(chunks) != len(vectors):
        raise ValueError("Each chunk must have one embedding")
    source_id = source_id or paper_source_id(user_id, topic_id, paper)
    now = datetime.now(UTC)
    await db.sources.update_one({"_id": source_id, "user_id": user_id}, {"$set": {**paper, "user_id": user_id, "topic_id": topic_id}, "$setOnInsert": {"created_at": now}}, upsert=True)
    points = []
    for index, (chunk, vector) in enumerate(zip(chunks, vectors)):
        digest = hashlib.sha256(chunk["text"].encode()).hexdigest()
        chunk_id = stable_id(source_id, index, digest)
        document = {**chunk, "user_id": user_id, "topic_id": topic_id, "source_id": source_id, "chunk_id": chunk_id}
        await db.chunks.update_one({"_id": chunk_id, "user_id": user_id}, {"$set": document, "$setOnInsert": {"created_at": now}}, upsert=True)
        points.append(models.PointStruct(id=chunk_id, vector=vector, payload={"source_id": source_id, "topic_id": topic_id, "chunk_id": chunk_id, "user_id": user_id}))
    if points:
        qdrant.upsert(collection_name="chunks", points=points, wait=True)
        await db.sources.update_one(
            {"_id": source_id, "user_id": user_id},
            {"$set": {"ingestion_complete": True, "chunk_count": len(points), "parse_method": chunks[0]["parse_method"]}},
        )
    return len(points)


def ensure_collection(qdrant, dimensions):
    if not qdrant.collection_exists("chunks"):
        qdrant.create_collection(collection_name="chunks", vectors_config=models.VectorParams(size=dimensions, distance=models.Distance.COSINE))
