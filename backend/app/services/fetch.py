import asyncio
import hashlib
import json
import logging
import re
import time
import xml.etree.ElementTree as ET

import httpx
from redis.asyncio import Redis
from redis.exceptions import RedisError

from app.config import Settings
from app.services.filter import deduplicate, normalize_doi

logger = logging.getLogger(__name__)
_semantic_lock = asyncio.Lock()
_semantic_last_request = 0.0


async def request_source(client, cache, source, url, params, headers=None, interval=1.0):
    global _semantic_last_request
    cache_key = "papers:" + hashlib.sha256(json.dumps([source, url, params], sort_keys=True).encode()).hexdigest()
    try:
        cached = await cache.get(cache_key)
        if cached:
            return cached.decode() if isinstance(cached, bytes) else cached
    except RedisError:
        logger.warning("Redis cache unavailable for %s", source)
    for attempt in range(3):
        try:
            if source == "semantic_scholar":
                async with _semantic_lock:
                    await asyncio.sleep(max(0, interval - (time.monotonic() - _semantic_last_request)))
                    _semantic_last_request = time.monotonic()
                    response = await client.get(url, params=params, headers=headers)
            else:
                response = await client.get(url, params=params, headers=headers)
            response.raise_for_status()
            try:
                await cache.set(cache_key, response.text, ex=86400)
            except RedisError:
                logger.warning("Redis cache unavailable for %s", source)
            return response.text
        except httpx.HTTPError as exc:
            if isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code < 500 and exc.response.status_code != 429:
                raise
            if attempt == 2:
                raise
            await asyncio.sleep(0.5 * 2**attempt)
    raise RuntimeError("Request failed")


def record(title, authors, pub_date, doi, url, source, retracted=False, full_text=False):
    return {"title": title or "", "authors": authors, "pub_date": pub_date, "doi": normalize_doi(doi) or None,
            "url": url, "source_type": source, "pub_status": "retracted" if retracted else "unknown",
            "full_text_available": bool(full_text)}


def openalex_abstract(index):
    if not index:
        return ""
    positions = sorted((position, word) for word, values in index.items() for position in values)
    return " ".join(word for _, word in positions)


def normalize(source, text):
    if source == "arxiv":
        root = ET.fromstring(text)
        ns = {"a": "http://www.w3.org/2005/Atom", "x": "http://arxiv.org/schemas/atom"}
        return [dict(record(" ".join((e.findtext("a:title", default="", namespaces=ns)).split()),
                       [a.findtext("a:name", default="", namespaces=ns) for a in e.findall("a:author", ns)],
                       e.findtext("a:published", namespaces=ns), e.findtext("x:doi", namespaces=ns),
                       e.findtext("a:id", namespaces=ns), source, full_text=True),
                     abstract=e.findtext("a:summary", default="", namespaces=ns),
                     pdf_url=next((link.get("href") for link in e.findall("a:link", ns) if link.get("title") == "pdf"), None)) for e in root.findall("a:entry", ns)]
    data = json.loads(text)
    if source == "semantic_scholar":
        return [dict(record(p.get("title"), [a.get("name", "") for a in p.get("authors", [])], p.get("publicationDate") or str(p.get("year") or ""),
                       (p.get("externalIds") or {}).get("DOI"), p.get("url"), source,
                       full_text=bool(p.get("isOpenAccess") or p.get("openAccessPdf"))), abstract=p.get("abstract") or "", pdf_url=(p.get("openAccessPdf") or {}).get("url")) for p in data.get("data", [])]
    if source == "openalex":
        return [dict(record(p.get("display_name"), [(a.get("author") or {}).get("display_name", "") for a in p.get("authorships", [])],
                       p.get("publication_date"), p.get("doi"), p.get("id"), source, p.get("is_retracted", False),
                       (p.get("open_access") or {}).get("is_oa", False)), abstract=openalex_abstract(p.get("abstract_inverted_index")), pdf_url=(p.get("best_oa_location") or {}).get("pdf_url")) for p in data.get("results", [])]
    papers = []
    for p in data.get("message", {}).get("items", []):
        date = (p.get("published") or p.get("issued") or {}).get("date-parts", [[]])[0]
        pub_date = "-".join(str(part).zfill(2) if i else str(part) for i, part in enumerate(date))
        authors = [" ".join(filter(None, [a.get("given"), a.get("family")])) for a in p.get("author", [])]
        papers.append(dict(record((p.get("title") or [""])[0], authors, pub_date, p.get("DOI"), p.get("URL"), source,
                             full_text=bool(p.get("link"))), abstract=re.sub(r"<[^>]+>", " ", p.get("abstract") or ""), pdf_url=next((link.get("URL") for link in p.get("link", []) if link.get("content-type") == "application/pdf"), None)))
    return papers


async def fetch_papers(query: str, maximum: int = 10, *, settings=None, client=None, cache=None):
    settings = settings or Settings()
    own_client, own_cache = client is None, cache is None
    client = client or httpx.AsyncClient(timeout=settings.fetch_timeout_seconds, follow_redirects=True)
    cache = cache or Redis.from_url(settings.redis_url, socket_connect_timeout=3, socket_timeout=3)
    sources = {
        "semantic_scholar": (settings.semantic_scholar_url, {"query": query, "limit": min(max(maximum, 10), 100), "fields": "title,abstract,authors,publicationDate,year,externalIds,url,isOpenAccess,openAccessPdf"}, {"x-api-key": settings.semantic_scholar_api_key}),
        "openalex": (settings.openalex_url, {"search": query, "per_page": 100, "api_key": settings.openalex_api_key}, None),
        "arxiv": (settings.arxiv_url, {"search_query": f"all:{query}", "start": 0, "max_results": max(maximum, 10)}, None),
        "crossref": (settings.crossref_url, {"query": query, "rows": max(maximum, 10)}, None),
    }
    async def fetch_one(source, config):
        try:
            response = await request_source(client, cache, source, *config, interval=settings.semantic_scholar_interval_seconds)
            return normalize(source, response)
        except httpx.HTTPStatusError as exc:
            logger.warning("Paper source %s returned HTTP %s", source, exc.response.status_code)
            return []
        except (httpx.HTTPError, ValueError, KeyError, ET.ParseError) as exc:
            logger.warning("Paper source %s failed (%s)", source, type(exc).__name__)
            return []
    try:
        results = await asyncio.gather(*(fetch_one(source, config) for source, config in sources.items()))
        # Round-robin keeps the first page representative of available sources.
        interleaved = [rows[i] for i in range(max(map(len, results), default=0)) for rows in results if i < len(rows)]
        return deduplicate(interleaved)[:maximum]
    finally:
        if own_client:
            await client.aclose()
        if own_cache:
            await cache.aclose()
