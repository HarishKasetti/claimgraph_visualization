"""User-scoped topics and ingestion of papers supplied by a user."""
import hashlib
import io
import re
import uuid
import xml.etree.ElementTree as ET
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any, Literal

import httpx
import pdfplumber
from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from qdrant_client import QdrantClient, models

from app.auth import UserResponse, get_current_user
from app.config import Settings
from app.db.mongo import get_db
from app.services.chunk import chunk_sections
from app.services.embed import SpecterEmbedder
from app.services.fetch import fetch_papers
from app.services.filter import normalize_doi
from app.services.parse import parse_paper, parse_pdfplumber, parse_tei
from app.services.store import ensure_collection, paper_source_id, store_paper

router = APIRouter(prefix="/api/v1/topics", tags=["topics"])
Mode = Literal["search_only", "upload_only", "upload_plus_search"]
DOI_PATTERN = re.compile(r"\b10\.\d{4,9}/[-._;()/:a-z0-9]+", re.IGNORECASE)
ARXIV_PATTERN = re.compile(
    r"^(?:arxiv:\s*|https?://(?:www\.)?arxiv\.org/(?:abs|pdf)/)?"
    r"(\d{4}\.\d{4,5}(?:v\d+)?|[a-z-]+(?:\.[a-z]{2})?/\d{7}(?:v\d+)?)(?:\.pdf)?$",
    re.IGNORECASE,
)


class TopicCreate(BaseModel):
    query: str = Field(min_length=1, max_length=1000)
    mode: Mode = "search_only"


class TopicResponse(BaseModel):
    id: str
    query: str
    mode: Mode
    created_at: datetime


class MetadataUpdate(BaseModel):
    title: str | None = Field(default=None, min_length=1, max_length=1000)
    doi: str | None = None


class PaperResponse(BaseModel):
    id: str
    title: str
    doi: str | None = None
    original_filename: str | None = None
    metadata_confirmed: bool
    duplicate: bool = False


def paper_response(paper, duplicate=False):
    return PaperResponse(id=str(paper["_id"]), title=paper["title"], doi=paper.get("doi"),
                         original_filename=paper.get("original_filename"),
                         metadata_confirmed=paper.get("metadata_confirmed", False), duplicate=duplicate)


async def owned_topic(db, user_id, topic_id):
    topic = await db.topics.find_one({"_id": topic_id, "user_id": user_id})
    if topic is None:
        raise HTTPException(status_code=404, detail="Topic not found")
    return topic


def upload_path(settings, user_id, topic_id, file_hash):
    # Hash all scope identifiers; never derive a path from the supplied filename.
    def scope(text):
        return hashlib.sha256(text.encode("utf-8")).hexdigest()
    configured_root = settings.upload_root
    root = (configured_root if configured_root.is_absolute() else Path(__file__).resolve().parents[2] / configured_root).resolve()
    path = (root / scope(user_id) / scope(topic_id) / f"{file_hash}.pdf").resolve()
    if not path.is_relative_to(root):
        raise ValueError("Upload path escapes configured storage")
    return path


def read_pdf_metadata(content):
    with pdfplumber.open(io.BytesIO(content)) as pdf:
        info = pdf.metadata or {}
        title = str(info.get("Title") or "").strip()
        text = pdf.pages[0].extract_text() if pdf.pages else ""
        match = DOI_PATTERN.search(text or "")
        return title, normalize_doi(match.group(0)) if match else None


async def parse_uploaded(content, client, settings):
    try:
        response = await client.post(f"{settings.grobid_url.rstrip('/')}/api/processFulltextDocument",
                                     files={"input": ("paper.pdf", content, "application/pdf")},
                                     data={"teiCoordinates": "p"})
        response.raise_for_status()
        sections = parse_tei(response.content)
        if sections:
            return sections
    except (httpx.HTTPError, ET.ParseError, ValueError):
        pass
    try:
        return parse_pdfplumber(content)
    except Exception as exc:  # reject corrupt user PDFs
        raise HTTPException(status_code=422, detail="PDF could not be parsed") from exc


def get_ingest_resources():
    settings = Settings()
    return QdrantClient(url=settings.qdrant_url), SpecterEmbedder(settings)


async def store_sections(db, user_id, topic_id, paper, sections, resources, *, source_id=None):
    chunks = chunk_sections(sections)
    if not chunks:
        raise HTTPException(status_code=422, detail="Paper contains no extractable text")
    qdrant, embedder = resources
    vectors = embedder.embed([paper["title"] + " [SEP] " + chunk["text"] for chunk in chunks])
    ensure_collection(qdrant, len(vectors[0]))
    source_id = source_id or paper_source_id(user_id, topic_id, paper)
    await store_paper(db, qdrant, user_id, topic_id, paper, chunks, vectors, source_id=source_id)
    return await db.sources.find_one({"_id": source_id, "user_id": user_id, "topic_id": topic_id})


@router.post("", response_model=TopicResponse, status_code=201)
async def create_topic(data: TopicCreate, user: Annotated[UserResponse, Depends(get_current_user)],
                       db: Annotated[Any, Depends(get_db)]):
    item = {"_id": str(uuid.uuid4()), "user_id": user.id, "query": data.query.strip(),
            "mode": data.mode, "created_at": datetime.now(UTC)}
    if not item["query"]:
        raise HTTPException(status_code=422, detail="Query cannot be blank")
    await db.topics.insert_one(item)
    return TopicResponse(id=item["_id"], query=item["query"], mode=item["mode"], created_at=item["created_at"])


async def checked_pdf(upload, settings):
    data = bytearray()
    while block := await upload.read(1024 * 1024):
        data.extend(block)
        if len(data) > settings.upload_max_bytes:
            raise HTTPException(status_code=413, detail="PDF exceeds 25 MB")
    if not data.startswith(b"%PDF-"):
        raise HTTPException(status_code=422, detail="File does not have a PDF signature")
    try:
        title, doi = read_pdf_metadata(bytes(data))
    except Exception as exc:  # malformed user input
        raise HTTPException(status_code=422, detail="Invalid PDF file") from exc
    return bytes(data), title, doi


async def resolve_identifier(identifier, settings):
    value = identifier.strip()
    arxiv = ARXIV_PATTERN.fullmatch(value)
    doi = normalize_doi(value)
    if not arxiv and not DOI_PATTERN.fullmatch(doi):
        raise HTTPException(status_code=422, detail="Identifier must be a DOI or arXiv ID")
    papers = await fetch_papers(arxiv.group(1) if arxiv else doi, 100, settings=settings)
    for paper in papers:
        if arxiv:
            url = paper.get("url") or ""
            result = ARXIV_PATTERN.fullmatch(url)
            if result and result.group(1).casefold().split("v", 1)[0] == arxiv.group(1).casefold().split("v", 1)[0]:
                return paper
        elif normalize_doi(paper.get("doi")) == doi:
            return paper
    raise HTTPException(status_code=422, detail=f"Paper identifier could not be resolved: {value}")


@router.post("/{topic_id}/papers", response_model=list[PaperResponse])
async def upload_papers(topic_id: str, user: Annotated[UserResponse, Depends(get_current_user)],
                        db: Annotated[Any, Depends(get_db)],
                        files: Annotated[list[UploadFile] | None, File()] = None,
                        identifiers: Annotated[list[str] | None, Form()] = None):
    await owned_topic(db, user.id, topic_id)
    settings = Settings()
    files = files or []
    identifiers = identifiers or []
    if len(files) > settings.upload_max_files:
        raise HTTPException(status_code=422, detail="At most 20 files per request")
    if not files and not identifiers:
        raise HTTPException(status_code=422, detail="Provide a PDF or identifier")
    validated = [(file, *await checked_pdf(file, settings)) for file in files]
    resolved = [await resolve_identifier(identifier, settings) for identifier in identifiers]
    resources = None
    results = []
    try:
        async with httpx.AsyncClient(timeout=settings.fetch_timeout_seconds, follow_redirects=True) as client:
            for file, content, title, doi in validated:
                file_hash = hashlib.sha256(content).hexdigest()
                existing = await db.sources.find_one({"user_id": user.id, "topic_id": topic_id, "file_hash": file_hash})
                if existing is None and doi:
                    existing = await db.sources.find_one({"user_id": user.id, "topic_id": topic_id, "doi": doi})
                if existing and existing.get("ingestion_complete"):
                    values = {"also_user_supplied": True}
                    if not existing.get("file_hash"):
                        if existing.get("pub_status") == "retracted":
                            raise HTTPException(status_code=422, detail="Retracted paper cannot be ingested as evidence")
                        sections = await parse_uploaded(content, client, settings)
                        if not sections:
                            raise HTTPException(status_code=422, detail="PDF contains no extractable text")
                        path = upload_path(settings, user.id, topic_id, file_hash)
                        path.parent.mkdir(parents=True, exist_ok=True)
                        created_file = False
                        try:
                            with path.open("xb") as stream:
                                stream.write(content)
                            created_file = True
                        except FileExistsError:
                            pass
                        values.update({"file_hash": file_hash, "original_filename": Path(
                            (file.filename or "paper.pdf").replace("\\", "/")).name})
                        managed = {"_id", "user_id", "topic_id", "created_at", "ingestion_complete", "chunk_count", "parse_method"}
                        source_paper = {key: value for key, value in existing.items() if key not in managed}
                        source_paper.update(values)
                        source_paper["full_text_available"] = True
                        try:
                            resources = resources or get_ingest_resources()
                            stored = await store_sections(db, user.id, topic_id, source_paper, sections, resources,
                                                          source_id=existing["_id"])
                        except Exception:
                            if created_file:
                                path.unlink(missing_ok=True)
                            raise
                        results.append(paper_response(stored, True))
                        continue
                    await db.sources.update_one({"_id": existing["_id"], "user_id": user.id,
                                                 "topic_id": topic_id}, {"$set": values})
                    existing.update(values)
                    results.append(paper_response(existing, True))
                    continue
                sections = await parse_uploaded(content, client, settings)
                if not sections:
                    raise HTTPException(status_code=422, detail="PDF contains no extractable text")
                path = upload_path(settings, user.id, topic_id, file_hash)
                path.parent.mkdir(parents=True, exist_ok=True)
                created_file = False
                try:
                    with path.open("xb") as stream:
                        stream.write(content)
                    created_file = True
                except FileExistsError:
                    pass
                paper = {"title": title or Path(file.filename or "paper.pdf").stem, "doi": doi,
                         "url": "sha256:" + file_hash, "file_hash": file_hash, "source_type": "user_upload",
                         "also_user_supplied": True,
                         "original_filename": Path((file.filename or "paper.pdf").replace("\\", "/")).name,
                         "title_confirmed": bool(title), "doi_confirmed": bool(doi),
                         "metadata_confirmed": bool(title and doi), "full_text_available": True,
                         "pub_status": "unknown", "authors": [], "pub_date": None}
                try:
                    resources = resources or get_ingest_resources()
                    stored = await store_sections(db, user.id, topic_id, paper, sections, resources)
                except Exception:  # clean up failed user ingestion before propagating
                    if created_file:
                        path.unlink(missing_ok=True)
                    raise
                results.append(paper_response(stored))
            for paper in resolved:
                if paper.get("pub_status") == "retracted":
                    raise HTTPException(status_code=422, detail="Retracted paper cannot be ingested as evidence")
                doi = normalize_doi(paper.get("doi")) or None
                existing = await db.sources.find_one({"user_id": user.id, "topic_id": topic_id, "doi": doi}) if doi else None
                if existing and existing.get("ingestion_complete"):
                    await db.sources.update_one({"_id": existing["_id"], "user_id": user.id,
                                                 "topic_id": topic_id}, {"$set": {"also_user_supplied": True}})
                    results.append(paper_response(existing, True))
                    continue
                sections = await parse_paper(paper, client, settings.grobid_url)
                paper = {**paper, "doi": doi, "source_type": "user_upload", "also_user_supplied": True,
                         "title_confirmed": bool(paper.get("title")), "doi_confirmed": bool(doi),
                         "metadata_confirmed": bool(paper.get("title") and doi)}
                resources = resources or get_ingest_resources()
                stored = await store_sections(db, user.id, topic_id, paper, sections, resources)
                results.append(paper_response(stored))
    finally:
        if resources:
            resources[0].close()
    return results


@router.patch("/{topic_id}/papers/{paper_id}", response_model=PaperResponse)
async def update_paper(topic_id: str, paper_id: str, data: MetadataUpdate,
                       user: Annotated[UserResponse, Depends(get_current_user)], db: Annotated[Any, Depends(get_db)]):
    await owned_topic(db, user.id, topic_id)
    source = await db.sources.find_one({"_id": paper_id, "user_id": user.id, "topic_id": topic_id})
    if source is None or (source.get("source_type") != "user_upload" and not source.get("also_user_supplied")):
        raise HTTPException(status_code=404, detail="Paper not found")
    if not data.model_fields_set:
        raise HTTPException(status_code=422, detail="Provide a title or DOI to update")
    doi = (normalize_doi(data.doi) or None) if "doi" in data.model_fields_set else source.get("doi")
    if doi and not DOI_PATTERN.fullmatch(doi):
        raise HTTPException(status_code=422, detail="Invalid DOI")
    existing = await db.sources.find_one({"user_id": user.id, "topic_id": topic_id, "doi": doi}) if doi else None
    if existing and existing["_id"] != paper_id:
        raise HTTPException(status_code=409, detail="DOI already exists in this topic")
    title = data.title.strip() if data.title is not None else source["title"]
    if not title:
        raise HTTPException(status_code=422, detail="Title cannot be blank")
    title_confirmed = bool(data.title and data.title.strip()) if "title" in data.model_fields_set else source.get(
        "title_confirmed", source.get("metadata_confirmed", False)
    )
    doi_confirmed = bool(doi) if "doi" in data.model_fields_set else source.get(
        "doi_confirmed", source.get("metadata_confirmed", False)
    )
    values = {"title": title, "doi": doi, "title_confirmed": title_confirmed,
              "doi_confirmed": doi_confirmed, "metadata_confirmed": bool(title_confirmed and doi_confirmed)}
    await db.sources.update_one({"_id": paper_id, "user_id": user.id, "topic_id": topic_id}, {"$set": values})
    return paper_response({**source, **values})


@router.get("/{topic_id}/papers/{paper_id}/file")
async def get_paper_file(topic_id: str, paper_id: str, user: Annotated[UserResponse, Depends(get_current_user)],
                         db: Annotated[Any, Depends(get_db)]):
    await owned_topic(db, user.id, topic_id)
    source = await db.sources.find_one({"_id": paper_id, "user_id": user.id, "topic_id": topic_id})
    if not source or not source.get("file_hash") or (source.get("source_type") != "user_upload" and not source.get("also_user_supplied")):
        raise HTTPException(status_code=404, detail="File not found")
    path = upload_path(Settings(), user.id, topic_id, source["file_hash"])
    if not path.is_file():
        raise HTTPException(status_code=404, detail="File not found")
    return FileResponse(path, media_type="application/pdf", filename=source.get("original_filename"))


@router.delete("/{topic_id}", status_code=204)
async def delete_topic(topic_id: str, user: Annotated[UserResponse, Depends(get_current_user)],
                       db: Annotated[Any, Depends(get_db)]):
    await owned_topic(db, user.id, topic_id)
    settings = Settings()
    qdrant = QdrantClient(url=settings.qdrant_url)
    try:
        if qdrant.collection_exists("chunks"):
            query = models.Filter(must=[models.FieldCondition(key="user_id", match=models.MatchValue(value=user.id)),
                                        models.FieldCondition(key="topic_id", match=models.MatchValue(value=topic_id))])
            qdrant.delete(collection_name="chunks", points_selector=models.FilterSelector(filter=query), wait=True)
    finally:
        qdrant.close()
    sources = await db.sources.find({"user_id": user.id, "topic_id": topic_id}).to_list(length=None)
    for source in sources:
        if source.get("file_hash"):
            path = upload_path(settings, user.id, topic_id, source["file_hash"])
            path.unlink(missing_ok=True)
    await db.chunks.delete_many({"user_id": user.id, "topic_id": topic_id})
    await db.sources.delete_many({"user_id": user.id, "topic_id": topic_id})
    await db.topics.delete_many({"_id": topic_id, "user_id": user.id})
