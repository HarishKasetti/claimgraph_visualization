import httpx


def reformulate(claim, settings):
    response = httpx.post(f"{settings.llm_base_url.rstrip('/')}/api/generate", json={"model": settings.llm_model, "prompt": f"Write one short academic search query for this claim. Return only the query: {claim}", "stream": False}, timeout=settings.fetch_timeout_seconds)
    response.raise_for_status()
    query = response.json().get("response", "").strip().strip('"')
    if not query:
        raise ValueError("LLM returned an empty search query")
    return query


async def retry_search(mode, claim, settings, user_id, topic_id, db, qdrant, embedder):
    """Keep upload-only evidence fixed, even when callers request a retry."""
    if mode == "upload_only":
        return False
    if mode not in ("search_only", "upload_plus_search"):
        raise ValueError("Unknown topic mode")
    from app.services.ingest import ingest_topic

    query = reformulate(claim, settings)
    await ingest_topic(query, 5, user_id, db, qdrant, embedder, settings, topic_id=topic_id)
    return True
