"""Import completed development reranker scores with frozen-protocol checks."""
import argparse
import csv
import json
import math
import os
import tempfile
from pathlib import Path
from zipfile import ZipFile

from filelock import FileLock, Timeout

from app.services.scifact_eval import read_jsonl, sha256_file
from app.services.scifact_freeze import require_frozen_protocol
from scripts.scifact_gate import candidates_for_claim

ROOT = Path(__file__).resolve().parents[2] / "eval"


def validate_gate_rows(rows, expected):
    count = 0
    for row in rows:
        if count >= len(expected):
            raise ValueError("Unexpected extra gate score")
        claim_id, doc_id, label = expected[count]
        if (row["claim_id"], row["doc_id"], row["relevant"]) != (claim_id, doc_id, label):
            raise ValueError("Gate scores do not match retrieval order and annotations")
        if not math.isfinite(float(row["score"])):
            raise ValueError("Gate score must be finite")
        count += 1
    if count != len(expected):
        raise ValueError(f"Gate scores are incomplete: {count}/{len(expected)}")
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    args = parser.parse_args()
    cache = ROOT / "cache"
    require_frozen_protocol(cache)
    retrieval_path = cache / "retrieval_dev.json"
    retrieval = json.loads(retrieval_path.read_text(encoding="utf-8"))
    manifest_path = ROOT / "splits.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    dev_path = ROOT / "data" / "claims_dev.jsonl"
    if (retrieval["split"] != "dev" or retrieval.get("claims_sha256") != sha256_file(dev_path)
            or retrieval["corpus"]["corpus_sha256"] != manifest["corpus_sha256"]):
        raise ValueError("Dev retrieval provenance does not match local data")
    claims = read_jsonl(dev_path)
    docs = {str(doc["doc_id"]): doc for doc in read_jsonl(ROOT / "data" / "corpus.jsonl")}
    if set(retrieval["results"]) != {str(claim["id"]) for claim in claims}:
        raise ValueError("Dev retrieval does not cover all claims")
    expected_rows = [row for claim in claims for row in candidates_for_claim(
        claim, retrieval["results"][str(claim["id"])], docs)]
    expected = [(str(row["claim_id"]), row["doc_id"], row["relevant"]) for row in expected_rows]
    tuning_meta = json.loads((cache / "gate_tuning.metadata.json").read_text(encoding="utf-8"))
    wanted = {"split_sha256": sha256_file(manifest_path), "corpus_sha256": manifest["corpus_sha256"],
              "retrieval_sha256": sha256_file(retrieval_path), "reranker_model": tuning_meta["reranker_model"],
              "rows": len(expected)}
    try:
        with FileLock(str(cache / "gate_dev.lock"), timeout=0), ZipFile(args.input) as archive:
            if set(archive.namelist()) != {"gate_dev.csv", "gate_dev.metadata.json"}:
                raise ValueError("Archive must contain only development gate scores and metadata")
            metadata = json.loads(archive.read("gate_dev.metadata.json"))
            if metadata != wanted:
                raise ValueError("Colab gate metadata does not match the frozen local inputs")
            target = cache / "gate_dev.csv"
            meta_target = cache / "gate_dev.metadata.json"
            if target.exists() or meta_target.exists():
                raise FileExistsError("Local development gate files already exist; they were preserved")
            with tempfile.NamedTemporaryFile(dir=cache, prefix="gate_import_", suffix=".tmp", delete=False) as temporary:
                temporary_path = Path(temporary.name)
                with archive.open("gate_dev.csv") as source:
                    while block := source.read(1024 * 1024):
                        temporary.write(block)
            try:
                with temporary_path.open(encoding="utf-8", newline="") as stream:
                    count = validate_gate_rows(csv.DictReader(stream), expected)
                with meta_target.open("x", encoding="utf-8") as stream:
                    json.dump(metadata, stream, indent=2)
                os.replace(temporary_path, target)
                print(f"Imported {count} verified development gate scores to {target}")
            finally:
                temporary_path.unlink(missing_ok=True)
    except Timeout as exc:
        raise SystemExit("Stop the local development gate scoring before importing.") from exc


if __name__ == "__main__":
    main()
