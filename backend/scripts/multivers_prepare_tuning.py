"""Prepare gated SciFact tuning inputs for upstream MultiVerS inference."""
import json
from pathlib import Path

from app.services.scifact_eval import read_jsonl, sha256_file

ROOT = Path(__file__).resolve().parents[2] / "eval"


def prepare(claims, corpus, records):
    claim_map = {str(row["id"]): row for row in claims}
    doc_map = {str(row["doc_id"]): row for row in corpus}
    if len(claim_map) != len(claims) or len(doc_map) != len(corpus):
        raise ValueError("Duplicate claim or document id")
    output, used = [], set()
    for record in records:
        claim_id = str(record["claim_id"])
        if claim_id not in claim_map:
            raise ValueError("Missing tuning claim")
        ids = sorted({str(window["doc_id"]) for window in record["windows"]}, key=int)
        if any(doc not in doc_map for doc in ids):
            raise ValueError("Missing gated document")
        used.update(ids)
        output.append({"id": claim_map[claim_id]["id"], "claim": claim_map[claim_id]["claim"],
                       "doc_ids": [int(doc) for doc in ids]})
    if len(output) != len(claims) or len({row["id"] for row in output}) != len(claims):
        raise ValueError("Tuning claims must be covered exactly once")
    return output, [doc_map[doc] for doc in sorted(used, key=int)]


def main():
    manifest_path = ROOT / "splits.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    claims_path, corpus_path = ROOT / "data" / "claims_train.jsonl", ROOT / "data" / "corpus.jsonl"
    if sha256_file(claims_path) != manifest["train_sha256"] or sha256_file(corpus_path) != manifest["corpus_sha256"]:
        raise ValueError("Dataset hashes do not match the split")
    record_path = ROOT / "cache" / "records_tuning_scifact.json"
    source = json.loads(record_path.read_text(encoding="utf-8"))
    if source["split"] != "tuning" or source["model"] != "scifact":
        raise ValueError("Expected tuning records")
    retrieval_path = ROOT / "cache" / "retrieval_tuning.json"
    if source["retrieval_sha256"] != sha256_file(retrieval_path):
        raise ValueError("Retrieval provenance mismatch")
    ids = set(manifest["splits"]["tuning"])
    claims = [row for row in read_jsonl(claims_path) if row["id"] in ids]
    if len(claims) != len(ids):
        raise ValueError("Incomplete tuning split")
    output, corpus = prepare(claims, read_jsonl(corpus_path), source["records"])
    directory = ROOT / "multivers_tuning_input"
    directory.mkdir(exist_ok=True)
    for filename, rows in (("claims.jsonl", output), ("corpus.jsonl", corpus)):
        with (directory / filename).open("x", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    metadata = {"split": "tuning", "split_sha256": sha256_file(manifest_path),
                "records_sha256": sha256_file(record_path), "retrieval_sha256": sha256_file(retrieval_path),
                "claims": len(output), "documents": len(corpus),
                "selection": "full-corpus retrieval then existing relevance gate; no gold injected"}
    with (directory / "metadata.json").open("x", encoding="utf-8") as stream:
        json.dump(metadata, stream, indent=2)
    print(f"Prepared {len(output)} claims and {len(corpus)} documents in {directory}")


if __name__ == "__main__":
    main()
