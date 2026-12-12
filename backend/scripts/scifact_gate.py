"""Score retrieved SciFact papers without inventing relevance judgments."""
import argparse
import csv
import json
from pathlib import Path

from app.services.scifact_eval import read_jsonl, sha256_file

ROOT = Path(__file__).resolve().parents[2] / "eval"


def candidates_for_claim(claim, retrieved_ids, documents):
    gold = set(map(str, claim["evidence"]))
    result = []
    for doc_id in map(str, retrieved_ids):
        if doc_id not in documents:
            raise ValueError(f"Retrieved document {doc_id} is missing from the corpus")
        document = documents[doc_id]
        result.append({"claim_id": claim["id"], "doc_id": doc_id,
                       "claim": claim["claim"], "title": document["title"],
                       "abstract": " ".join(document["abstract"]),
                       "relevant": "true" if doc_id in gold else ""})
    return result


def score_candidates(split="tuning"):
    from sentence_transformers import CrossEncoder

    from app.config import Settings

    settings = Settings()
    if split == "dev":
        tuning_meta = json.loads((ROOT / "cache" / "gate_tuning.metadata.json").read_text(encoding="utf-8"))
        if settings.reranker_model != tuning_meta["reranker_model"]:
            raise ValueError("Dev reranker differs from the tuned reranker")
    manifest = json.loads((ROOT / "splits.json").read_text(encoding="utf-8"))
    train_path = ROOT / "data" / "claims_train.jsonl"
    corpus_path = ROOT / "data" / "corpus.jsonl"
    if manifest["train_sha256"] != sha256_file(train_path) or manifest["corpus_sha256"] != sha256_file(corpus_path):
        raise ValueError("Dataset changed since split creation")
    if split == "dev":
        from app.services.scifact_freeze import require_frozen_protocol

        require_frozen_protocol(ROOT / "cache")
    retrieval_path = ROOT / "cache" / f"retrieval_{split}.json"
    retrieval = json.loads(retrieval_path.read_text(encoding="utf-8"))
    if retrieval["split"] != split or retrieval["corpus"]["corpus_sha256"] != manifest["corpus_sha256"]:
        raise ValueError("Retrieval has mismatched provenance")
    if split == "dev":
        dev_path = ROOT / "data" / "claims_dev.jsonl"
        if retrieval.get("claims_sha256") != sha256_file(dev_path):
            raise ValueError("Dev claims differ from the saved retrieval")
        claims = read_jsonl(dev_path)
    else:
        claims = [c for c in read_jsonl(train_path) if c["id"] in set(manifest["splits"][split])]
    if set(retrieval["results"]) != {str(claim["id"]) for claim in claims}:
        raise ValueError("Retrieval results do not cover the complete split")
    docs = {str(doc["doc_id"]): doc for doc in read_jsonl(corpus_path)}
    rows = [row for claim in claims for row in candidates_for_claim(
        claim, retrieval["results"][str(claim["id"])], docs)]
    path = ROOT / "cache" / f"gate_{split}.csv"
    metadata_path = ROOT / "cache" / f"gate_{split}.metadata.json"
    metadata = {"split_sha256": sha256_file(ROOT / "splits.json"), "corpus_sha256": manifest["corpus_sha256"],
                "retrieval_sha256": sha256_file(retrieval_path),
                "reranker_model": settings.reranker_model, "rows": len(rows)}
    completed = 0
    if path.exists():
        if not metadata_path.exists() or json.loads(metadata_path.read_text(encoding="utf-8")) != metadata:
            raise ValueError("Existing gate scores have different or missing provenance")
        with path.open(encoding="utf-8", newline="") as stream:
            for previous in csv.DictReader(stream):
                if completed >= len(rows) or (previous["claim_id"], previous["doc_id"]) != (
                    str(rows[completed]["claim_id"]), rows[completed]["doc_id"]
                ):
                    raise ValueError("Existing gate scores have inconsistent candidate ordering")
                float(previous["score"])
                completed += 1
    else:
        metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    if completed == len(rows):
        print(f"All {completed} candidate pairs already scored")
        return
    print(f"Resuming at {completed}/{len(rows)} pairs", flush=True)
    reranker = CrossEncoder(settings.reranker_model)
    with path.open("a", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["claim_id", "doc_id", "claim", "title", "abstract", "score", "relevant"])
        if completed == 0:
            writer.writeheader()
        for start in range(completed, len(rows), 32):
            batch = rows[start:start + 32]
            scores = reranker.predict([(row["claim"], row["abstract"]) for row in batch])
            for row, score in zip(batch, scores):
                writer.writerow({**row, "score": float(score)})
            stream.flush()
            print(f"Scored {min(start + len(batch), len(rows))}/{len(rows)} pairs", flush=True)
    print(f"Saved scored candidates to {path}. Blank relevance values are unjudged.")


def main():
    from filelock import FileLock, Timeout

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["tuning", "calibration", "dev"], default="tuning")
    args = parser.parse_args()
    (ROOT / "cache").mkdir(exist_ok=True)
    try:
        with FileLock(str(ROOT / "cache" / f"gate_{args.split}.lock"), timeout=0):
            score_candidates(args.split)
    except Timeout as exc:
        raise SystemExit("Another gate scoring process is already running") from exc


if __name__ == "__main__":
    main()
