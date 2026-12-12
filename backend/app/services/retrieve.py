import hashlib
import json
import math
import re
from pathlib import Path

from qdrant_client import models

STOP_WORDS = frozenset(["a", "an", "and", "are", "as", "at", "be", "by", "can", "does", "for", "from", "has", "have", "in", "is", "it", "of", "on", "or", "that", "the", "to", "was", "were", "will", "with", "improves", "improves", "reduces", "reduce", "reduction", "increases", "increase", "causes", "cause", "cures", "cure", "treats", "treat", "treatment", "effects", "effect", "adults", "adult", "people", "patients", "humans", "human", "body"])


def claim_terms(text):
    return {word for word in re.findall(r"[a-z0-9]+", text.casefold()) if len(word) > 2 and word not in STOP_WORDS}


def has_claim_coverage(claim, text, threshold):
    required = claim_terms(claim)
    if not required:
        return False
    present = claim_terms(text)
    return len(required & present) / len(required) >= threshold


def validated_relevance_threshold(settings):
    """Load only a threshold tied to the scored, reviewed tuning sample."""
    configured = settings.relevance_threshold_path
    path = configured if configured.is_absolute() else Path(__file__).resolve().parents[3] / configured
    try:
        artifact = json.loads(path.read_text(encoding="utf-8"))
        for key, filename in (("scored_sha256", "gate_tuning_clean.csv"),
                              ("judgments_sha256", "gate_tuning_to_judge.csv"),
                              ("source_metadata_sha256", "gate_tuning.metadata.json")):
            digest = hashlib.sha256((path.parent / filename).read_bytes()).hexdigest()
            if digest != artifact[key]:
                raise ValueError("Relevance tuning inputs have changed")
        metadata = json.loads((path.parent / "gate_tuning.metadata.json").read_text(encoding="utf-8"))
        if metadata["reranker_model"] != settings.reranker_model:
            raise ValueError("Relevance threshold was tuned for a different reranker")
        value = float(artifact["threshold"])
        if not math.isfinite(value) or artifact["counts"]["sample_false"] < 1:
            raise ValueError("Relevance threshold lacks valid negative judgments")
        return value
    except (OSError, KeyError, TypeError, json.JSONDecodeError) as exc:
        raise ValueError("A matching validation-tuned relevance threshold is required") from exc


def filter_candidates(claim, candidates, reranker, settings, *, threshold=None):
    if not candidates:
        return []
    scores = reranker.predict([(claim, item["chunk"]["text"]) for item in candidates])
    for item, score in zip(candidates, scores):
        item["relevance"] = float(score)
    cutoff = settings.relevance_threshold if threshold is None else threshold
    return sorted((x for x in candidates if x["relevance"] >= cutoff), key=lambda x: x["relevance"], reverse=True)


def retrieve(qdrant, db, user_id, topic_id, claim, embedder, reranker, settings, mode="search_only"):
    threshold = validated_relevance_threshold(settings)
    vector = embedder.embed([claim])[0]
    if mode not in ("search_only", "upload_only", "upload_plus_search"):
        raise ValueError("Unknown topic mode")
    conditions = [models.FieldCondition(key="topic_id", match=models.MatchValue(value=topic_id)),
                  models.FieldCondition(key="user_id", match=models.MatchValue(value=user_id))]
    if mode != "upload_plus_search":
        mode_filter = ({"$or": [{"source_type": "user_upload"}, {"also_user_supplied": True}]}
                       if mode == "upload_only" else {"source_type": {"$ne": "user_upload"}})
        allowed_query = {"user_id": user_id, "topic_id": topic_id,
                         "pub_status": {"$ne": "retracted"}, **mode_filter}
        allowed = [str(source["_id"]) for source in db.sources.find(allowed_query, {"_id": 1})]
        if not allowed:
            return vector, []
        conditions.append(models.FieldCondition(key="source_id", match=models.MatchAny(any=allowed)))
    matches = qdrant.query_points(collection_name="chunks", query=vector, limit=settings.retrieval_limit, with_vectors=True,
        query_filter=models.Filter(must=conditions)).points
    candidates = []
    for match in matches:
        chunk = db.chunks.find_one({"_id": match.payload["chunk_id"], "user_id": user_id, "topic_id": topic_id})
        if not chunk:
            continue
        source_query = {"_id": chunk["source_id"], "user_id": user_id, "topic_id": topic_id,
                        "pub_status": {"$ne": "retracted"}}
        if mode != "upload_plus_search":
            source_query.update(mode_filter)
        source = db.sources.find_one(source_query)
        if source:
            candidates.append({"chunk": chunk, "source": source, "vector": match.vector})
    return vector, filter_candidates(claim, candidates, reranker, settings, threshold=threshold)
