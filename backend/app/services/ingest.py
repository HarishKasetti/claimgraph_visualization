from datetime import UTC, datetime

import httpx

from app.services.chunk import chunk_sections
from app.services.fetch import fetch_papers
from app.services.parse import parse_paper
from app.services.store import (
    ensure_collection,
    paper_source_id,
    stable_id,
    store_paper,
)


async def ingest_topic(query, maximum, user_id, db, qdrant, embedder, settings, topic_id=None):
    topic_id = topic_id or stable_id(user_id, " ".join(query.casefold().split()))
    await db.topics.update_one({"_id": topic_id, "user_id": user_id}, {"$setOnInsert": {"user_id": user_id, "query": query, "created_at": datetime.now(UTC)}}, upsert=True)
    papers = await fetch_papers(query, maximum, settings=settings)
    counts = {"papers": 0, "full_text": 0, "abstract_only": 0, "chunks": 0, "skipped": 0}
    async with httpx.AsyncClient(timeout=settings.fetch_timeout_seconds, follow_redirects=True) as client:
        for paper in papers:
            if paper.get("pub_status") == "retracted":
                counts["skipped"] += 1
                continue
            source_id = paper_source_id(user_id, topic_id, paper)
            existing = await db.sources.find_one({"_id": source_id, "user_id": user_id, "ingestion_complete": True})
            if existing:
                counts["papers"] += 1
                counts["chunks"] += existing["chunk_count"]
                counts["abstract_only" if existing["parse_method"] == "abstract" else "full_text"] += 1
                continue
            sections = await parse_paper(paper, client, settings.grobid_url)
            chunks = chunk_sections(sections)
            if not chunks:
                counts["skipped"] += 1
                continue
            vectors = embedder.embed([paper["title"] + " [SEP] " + c["text"] for c in chunks])
            ensure_collection(qdrant, len(vectors[0]))
            counts["chunks"] += await store_paper(db, qdrant, user_id, topic_id, paper, chunks, vectors)
            counts["papers"] += 1
            counts["abstract_only" if sections[0]["parse_method"] == "abstract" else "full_text"] += 1
    return counts
