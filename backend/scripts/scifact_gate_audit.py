"""Audit and normalize completed tuning scores, preserving the original CSV."""
import csv
import json
from pathlib import Path

from app.services.scifact_eval import sha256_file

ROOT = Path(__file__).resolve().parents[2] / "eval" / "cache"


def deduplicate_rows(rows, expected_keys):
    unique = {}
    for row in rows:
        key = (row["claim_id"], row["doc_id"])
        if key in unique and unique[key] != row:
            raise ValueError(f"Conflicting duplicates for {key}")
        unique[key] = row
    if set(unique) != set(expected_keys) or len(expected_keys) != len(set(expected_keys)):
        raise ValueError("Scores do not match all expected retrieved candidates")
    return [unique[key] for key in expected_keys]


def main():
    source = ROOT / "gate_tuning.csv"
    meta = json.loads((ROOT / "gate_tuning.metadata.json").read_text(encoding="utf-8"))
    retrieval_path = ROOT / "retrieval_tuning.json"
    if sha256_file(retrieval_path) != meta["retrieval_sha256"]:
        raise ValueError("Retrieval results no longer match scored data")
    retrieval = json.loads(retrieval_path.read_text(encoding="utf-8"))
    keys = [(claim_id, str(doc)) for claim_id, documents in retrieval["results"].items() for doc in documents]
    with source.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames
        rows = list(reader)
    clean = deduplicate_rows(rows, keys)
    if len(clean) != meta["rows"]:
        raise ValueError("Candidate count does not match scorer metadata")
    target = ROOT / "gate_tuning_clean.csv"
    with target.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(clean)
    print(f"Read {len(rows)} rows; wrote {len(clean)} unique candidates to {target}")
    print(f"Judged positive: {sum(row['relevant'] == 'true' for row in clean)}; "
          f"judged negative: {sum(row['relevant'] == 'false' for row in clean)}; "
          f"unjudged: {sum(not row['relevant'] for row in clean)}")


if __name__ == "__main__":
    main()
