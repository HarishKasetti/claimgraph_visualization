import argparse
import asyncio
import logging

import httpx
from bson import ObjectId
from motor.motor_asyncio import AsyncIOMotorClient
from pymongo import MongoClient
from qdrant_client import QdrantClient
from redis import Redis
from sentence_transformers import CrossEncoder

from app.config import Settings
from app.services.calibrate import confidence
from app.services.claim_assessment import assess_claim
from app.services.embed import SpecterEmbedder
from app.services.geometry import distances
from app.services.retrieve import retrieve
from app.services.retry import retry_search
from app.services.stance import StanceClassifier, evidence_windows
from app.services.verdict import (
    aggregate_papers,
    decide_from_papers,
    enough_relevant_evidence,
)

logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--topic", required=True)
    parser.add_argument("--claim", required=True)
    parser.add_argument("--user-id")
    args = parser.parse_args()
    settings = Settings()
    mongo = MongoClient(settings.mongo_url)
    async_mongo = AsyncIOMotorClient(settings.mongo_url)
    qdrant = QdrantClient(url=settings.qdrant_url)
    cache = Redis.from_url(settings.redis_url, socket_connect_timeout=3, socket_timeout=3)
    try:
        db = mongo[settings.mongo_database]
        if args.user_id:
            if not ObjectId.is_valid(args.user_id) or not db.users.find_one({"_id": ObjectId(args.user_id), "user_id": args.user_id}):
                parser.error("User not found")
            user_id = args.user_id
        else:
            users = list(db.users.find({}, {"_id": 1}).limit(2))
            if len(users) != 1:
                parser.error("Specify --user-id unless exactly one registered user exists")
            user_id = str(users[0]["_id"])
        topic = db.topics.find_one({"_id": args.topic, "user_id": user_id})
        if not topic:
            parser.error("Topic not found for this user")
        mode = topic.get("mode", "search_only")
        try:
            assessment = assess_claim(args.claim, settings)
        except (httpx.HTTPError, ValueError, TypeError, KeyError) as exc:
            parser.error(f"Claim assessment unavailable: {type(exc).__name__}; check the local LLM")
        if not assessment["verifiable"]:
            print("Verdict: Unverifiable\nConfidence: unavailable\nRetries: 0\nsupport: no plane\noppose: no plane\nneutral: no plane")
            return
        embedder = SpecterEmbedder(settings)
        reranker = CrossEncoder(settings.reranker_model)
        classifier = StanceClassifier(settings, cache)
        retries = 0
        while True:
            vector, relevant = retrieve(qdrant, db, user_id, args.topic, args.claim, embedder, reranker, settings, mode)
            evidence = evidence_windows(relevant)
            stances = classifier.classify(args.claim, evidence)
            groups = {label: [] for label in ("support", "oppose", "neutral")}
            for item, stance in zip(evidence, stances):
                item["stance"] = stance
                groups[stance["label"]].append(item["vector"])
            geometry = distances(vector, groups, settings.min_plane_points, settings.max_plane_components)
            paper_stances = aggregate_papers(evidence, settings.stance_probability_threshold)
            ambiguity = any(label == "support" for _, label in paper_stances) and any(label == "oppose" for _, label in paper_stances)
            if mode == "upload_only" or not ambiguity or retries >= min(settings.max_retries, 2):
                break
            try:
                asyncio.run(retry_search(mode, args.claim, settings, user_id, args.topic,
                                         async_mongo[settings.mongo_database], qdrant, embedder))
            except (httpx.HTTPError, ValueError) as exc:
                logger.warning("Retry unavailable: %s", type(exc).__name__)
                break
            retries += 1
        score = max((max(x["stance"]["probabilities"].values()) for x in evidence), default=0.0)
        certainty, calibrated = confidence(score, settings.calibrator_path)
        papers = aggregate_papers(evidence, settings.stance_probability_threshold)
        verdict = (decide_from_papers(papers, settings, conditional=assessment["conditional"])
                   if enough_relevant_evidence(relevant, settings) else "Insufficient Evidence")
        winning_label = {"Supported": "support", "Contradicted": "oppose"}.get(verdict)
        certainty_text = f"{certainty:.3f}" if calibrated else "unavailable (uncalibrated)"
        print(f"Verdict: {verdict}\nConfidence: {certainty_text}\nRetries: {retries}")
        count = len({item["chunk"]["source_id"] for item in relevant})
        coverage = {"upload_only": "uploaded papers only", "search_only": "searched papers",
                    "upload_plus_search": "uploaded and searched papers"}[mode]
        print(f"Coverage: mode={mode}; based on {count} {coverage}")
        for label, detail in geometry.items():
            value = detail["distance"]
            print(f"{label}: {value:.4f} ({detail['method']})" if value is not None else f"{label}: no plane")
        displayed = sorted(evidence, key=lambda item: item["stance"]["label"] == winning_label, reverse=True) if winning_label and verdict != "Insufficient Evidence" else evidence
        for item in displayed[:5]:
            chunk = item["chunk"]
            print(f"Evidence {chunk['chunk_id']}: {item['source']['title']} | {chunk.get('section') or 'Unknown section'} | page {chunk.get('page') or 'unknown'} | {item['stance']['label']}")
    finally:
        cache.close()
        qdrant.close()
        mongo.close()
        async_mongo.close()


if __name__ == "__main__":
    main()
