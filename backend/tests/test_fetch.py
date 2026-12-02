from types import SimpleNamespace

import httpx
import pytest

from app.services.fetch import fetch_papers, request_source


class Cache:
    def __init__(self):
        self.data = {}

    async def get(self, key):
        return self.data.get(key)

    async def set(self, key, value, ex):
        assert ex == 86400
        self.data[key] = value


@pytest.mark.asyncio
async def test_forbidden_is_not_retried():
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(403)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(httpx.HTTPStatusError):
            await request_source(client, Cache(), "arxiv", "https://arxiv.test", {})
    assert len(calls) == 1


@pytest.mark.asyncio
async def test_failure_duplicates_retraction_and_cache(monkeypatch):
    calls = []
    async def no_sleep(delay):
        pass
    monkeypatch.setattr("app.services.fetch.asyncio.sleep", no_sleep)

    def handler(request):
        calls.append(request)
        if request.url.host == "semantic.test":
            assert request.headers["x-api-key"] == "semantic-key"
            return httpx.Response(500)
        if request.url.host == "openalex.test":
            assert request.url.params["api_key"] == "openalex-key"
            assert request.url.params["per_page"] == "100"
            return httpx.Response(200, json={"results": [{"display_name": "A paper", "doi": "https://doi.org/10.1234/test", "is_retracted": True}]})
        if request.url.host == "crossref.test":
            return httpx.Response(200, json={"message": {"items": [{"title": ["A paper"], "DOI": "10.1234/TEST"}, {"title": ["Another paper"], "DOI": "10.1234/other"}]}})
        return httpx.Response(200, text="<feed xmlns='http://www.w3.org/2005/Atom'></feed>")

    settings = SimpleNamespace(semantic_scholar_url="https://semantic.test", openalex_url="https://openalex.test", arxiv_url="https://arxiv.test", crossref_url="https://crossref.test", semantic_scholar_api_key="semantic-key", openalex_api_key="openalex-key", semantic_scholar_interval_seconds=0)
    cache = Cache()
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        papers = await fetch_papers("topic", settings=settings, client=client, cache=cache)
        assert len(papers) == 2
        assert papers[0]["pub_status"] == "retracted"
        assert papers[0]["doi"] == "10.1234/test"
        assert len(calls) == 6
        await fetch_papers("topic", settings=settings, client=client, cache=cache)
        assert len(calls) == 9  # Only the failed source is retried; successful responses are cached.
