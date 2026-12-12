"""Evaluate the current geometry on a deterministic SciFact holdout sample.

This diagnostic uses annotated cited abstracts plus distractors, not live retrieval.
It does not fit thresholds or report end-to-end performance.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

from redis import Redis
from sentence_transformers import CrossEncoder

from app.config import Settings
from app.services.embed import SpecterEmbedder
from app.services.geometry import distances
from app.services.retrieve import filter_candidates, has_claim_coverage
from app.services.stance import StanceClassifier
from app.services.verdict import aggregate_papers, decide_from_papers


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def evaluate(limit, inspect_id=None, reranker_only=False):
    root = Path(__file__).resolve().parents[2] / "eval" / "data"
    corpus = {str(item["doc_id"]): item for item in read_jsonl(root / "corpus.jsonl")}
    claims = read_jsonl(root / "claims_dev.jsonl")
    # Interleave labels so the sample is not determined by the dataset's ordering.
    grouped = {"support": [], "oppose": [], "neutral": []}
    for claim in claims:
        labels = {ev["label"] for records in claim["evidence"].values() for ev in records}
        label = "support" if labels == {"SUPPORT"} else "oppose" if labels == {"CONTRADICT"} else "neutral" if not labels else None
        if label:
            grouped[label].append(claim)
    selected = [(label, claim) for i in range(limit) for label, rows in grouped.items() if i < len(rows) for claim in [rows[i]]][:limit]
    if inspect_id is not None:
        selected = [(label, claim) for label, rows in grouped.items() for claim in rows if claim["id"] == inspect_id]
        if not selected:
            raise ValueError("Claim ID not found in the validation set")
    settings = Settings()
    if reranker_only:
        settings.min_claim_term_coverage = 0
    cache = Redis.from_url(settings.redis_url)
    embedder = SpecterEmbedder(settings)
    classifier = StanceClassifier(settings, cache)
    reranker = CrossEncoder(settings.reranker_model)
    counts = Counter()
    try:
        for expected, claim in selected:
            cited = [str(doc) for doc in claim["cited_doc_ids"] if str(doc) in corpus]
            # Fixed distractors make comparisons reproducible, not necessarily realistic.
            documents = (cited + [key for key in sorted(corpus) if key not in cited][:4])[:8]
            items = []
            for doc_id in documents:
                doc = corpus[doc_id]
                items.append({"chunk": {"chunk_id": f"scifact:{doc_id}", "source_id": doc_id, "text": " ".join(doc["abstract"]), "title": doc["title"]}})
            if not items:
                continue
            if inspect_id is not None:
                scores = reranker.predict([(claim["claim"], item["chunk"]["text"]) for item in items])
                for item, score in zip(items, scores):
                    covered = has_claim_coverage(claim["claim"], item["chunk"]["text"], settings.min_claim_term_coverage)
                    print(f"document {item['chunk']['source_id']}: reranker={float(score):.3f}, term_coverage={covered}, cited={item['chunk']['source_id'] in cited}", flush=True)
            items = filter_candidates(claim["claim"], items, reranker, settings)
            vectors = embedder.embed([claim["claim"]] + [item["chunk"]["title"] + " [SEP] " + item["chunk"]["text"] for item in items])
            labels = classifier.classify(claim["claim"], items)
            for item, stance in zip(items, labels):
                item["stance"] = stance
            classes = {label: [] for label in grouped}
            for vector, result in zip(vectors[1:], labels):
                classes[result["label"]].append(vector)
            result = distances(vectors[0], classes, settings.min_plane_points, settings.max_plane_components)
            present = {label: item["distance"] for label, item in result.items() if item["distance"] is not None}
            predicted = min(present, key=present.get) if present else "none"
            counts[(expected, predicted)] += 1
            verdict = decide_from_papers(aggregate_papers(items, settings.stance_probability_threshold), settings)
            print(f"claim {claim['id']}: expected={expected} nearest={predicted} verdict={verdict}", flush=True)
        print("Confusion counts:")
        for key, count in sorted(counts.items()):
            print(f"expected={key[0]} nearest={key[1]} count={count}")
        print("Diagnostic only: cited abstracts plus fixed distractors; no threshold or confidence validation.")
    finally:
        cache.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=12)
    parser.add_argument("--inspect-id", type=int)
    parser.add_argument("--reranker-only", action="store_true", help="Diagnostic comparison without the term coverage gate")
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be positive")
    evaluate(args.limit, args.inspect_id, args.reranker_only)


if __name__ == "__main__":
    main()
