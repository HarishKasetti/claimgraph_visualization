"""Create split-safe evidence-vote records from genuine retrieval and NLI scores.

Development records require a matching frozen protocol. Input streams must contain every retrieved pair, even
though only papers passing the independently tuned gate enter the output.
"""
import argparse
import csv
import json
import math
from pathlib import Path

from app.services.scifact_eval import LABELS, claim_label, read_jsonl, sha256_file

ROOT = Path(__file__).resolve().parents[2] / "eval"


def make_records(claims, retrieval, gate_rows, nli_rows, gate_threshold):
    """Use only retrieval results with a matching score and NLI prediction."""
    if not math.isfinite(gate_threshold):
        raise ValueError("Gate threshold must be finite")
    claim_map = {str(claim["id"]): claim for claim in claims}
    if len(claim_map) != len(claims) or set(claim_map) != set(retrieval):
        raise ValueError("Claims and retrieval results must have exactly matching unique ids")
    expected = [(claim_id, str(doc_id)) for claim_id, docs in retrieval.items() for doc_id in docs]
    if len(set(expected)) != len(expected):
        raise ValueError("Duplicate retrieval candidate")
    scores = {}
    for row in gate_rows:
        key = (str(row["claim_id"]), str(row["doc_id"]))
        if key in scores:
            raise ValueError("Duplicate gate score")
        value = float(row["score"])
        if not math.isfinite(value):
            raise ValueError("Gate score must be finite")
        scores[key] = value
    if set(scores) != set(expected):
        raise ValueError("Gate scores must cover every retrieved candidate")
    records = {}
    for key, claim in claim_map.items():
        gold = claim_label(claim)
        if gold not in (*LABELS, "MIXED"):
            raise ValueError(f"Claim {key} has an unsupported gold label")
        records[key] = {"claim_id": key, "gold": gold, "windows": [], "score": 0.0}
    seen = set()
    for row in nli_rows:
        key = (str(row["claim_id"]), str(row["doc_id"]))
        if key not in scores or key in seen:
            raise ValueError("NLI results must match unique retrieved candidates")
        seen.add(key)
        if scores[key] < gate_threshold:
            continue
        for window in row["windows"]:
            probabilities = window["probabilities"]
            if set(probabilities) != {"support", "oppose", "neutral"}:
                raise ValueError("NLI window must include all stance probabilities")
            values = [float(value) for value in probabilities.values()]
            if any(not math.isfinite(value) or not 0 <= value <= 1 for value in values):
                raise ValueError("NLI probabilities must be finite and in [0, 1]")
            record = records[key[0]]
            entry = {"doc_id": key[1], "probabilities": probabilities}
            if "hidden_state" in window:
                entry["hidden_state"] = window["hidden_state"]
            if "sentences" in window:
                entry["sentences"] = window["sentences"]
            record["windows"].append(entry)
            record["score"] = max(record["score"], *values)
    if seen != set(expected):
        raise ValueError("NLI results must cover every retrieved candidate")
    return [records[claim_id] for claim_id in retrieval]


def stream_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def main():
    from app.config import Settings

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", required=True, choices=["tuning", "calibration", "dev"])
    parser.add_argument("--model", required=True, choices=["baseline", "scifact"])
    args = parser.parse_args()
    cache = ROOT / "cache"
    if args.split == "dev":
        from app.services.scifact_freeze import require_frozen_protocol

        require_frozen_protocol(cache)
    split_path = ROOT / "splits.json"
    manifest = json.loads(split_path.read_text(encoding="utf-8"))
    train_path = ROOT / "data" / "claims_train.jsonl"
    corpus_path = ROOT / "data" / "corpus.jsonl"
    if sha256_file(train_path) != manifest["train_sha256"] or sha256_file(corpus_path) != manifest["corpus_sha256"]:
        raise ValueError("Dataset differs from the saved split")
    threshold_path = cache / "gate_tuning_threshold.json"
    threshold = json.loads(threshold_path.read_text(encoding="utf-8"))
    for key, path in (("scored_sha256", cache / "gate_tuning_clean.csv"),
                      ("judgments_sha256", cache / "gate_tuning_to_judge.csv"),
                      ("source_metadata_sha256", cache / "gate_tuning.metadata.json")):
        if threshold[key] != sha256_file(path):
            raise ValueError("Gate threshold provenance has changed")
    retrieval_path = cache / f"retrieval_{args.split}.json"
    retrieval = json.loads(retrieval_path.read_text(encoding="utf-8"))
    if retrieval["split"] != args.split or retrieval["corpus"]["corpus_sha256"] != manifest["corpus_sha256"]:
        raise ValueError("Retrieval provenance mismatch")
    if args.split == "dev" and retrieval.get("claims_sha256") != sha256_file(ROOT / "data" / "claims_dev.jsonl"):
        raise ValueError("Dev claim data differs from the saved retrieval")
    gate_path = cache / ("gate_tuning_clean.csv" if args.split == "tuning" else f"gate_{args.split}.csv")
    gate_meta = json.loads((cache / f"gate_{args.split}.metadata.json").read_text(encoding="utf-8"))
    nli_path = cache / f"nli_{args.split}_{args.model}.jsonl"
    nli_meta = json.loads((cache / f"nli_{args.split}_{args.model}.metadata.json").read_text(encoding="utf-8"))
    tuning_meta = json.loads((cache / "gate_tuning.metadata.json").read_text(encoding="utf-8"))
    settings = Settings()
    from scripts.scifact_nli import portable_metadata

    nli_meta = portable_metadata(nli_meta)
    expected_model = settings.nli_model if args.model == "baseline" else "scifact_nli"
    expected_weights = None if args.model == "baseline" else sha256_file(ROOT / "models" / "scifact_nli" / "model.safetensors")
    if (gate_meta["split_sha256"] != sha256_file(split_path)
            or gate_meta["retrieval_sha256"] != sha256_file(retrieval_path)
            or gate_meta["reranker_model"] != tuning_meta["reranker_model"]
            or nli_meta["split_sha256"] != sha256_file(split_path)
            or nli_meta["retrieval_sha256"] != sha256_file(retrieval_path)
            or nli_meta["split"] != args.split or nli_meta["model"] != expected_model
            or nli_meta["weights_sha256"] != expected_weights):
        raise ValueError("Model scoring provenance does not match this evaluation")
    if args.split == "dev":
        claims = read_jsonl(ROOT / "data" / "claims_dev.jsonl")
        selected = {claim["id"] for claim in claims}
    else:
        selected = set(manifest["splits"][args.split])
        claims = [claim for claim in read_jsonl(train_path) if claim["id"] in selected]
    if len(claims) != len(selected):
        raise ValueError("Incomplete split")
    with gate_path.open(encoding="utf-8", newline="") as stream:
        scores = list(csv.DictReader(stream))
    records = make_records(claims, retrieval["results"], scores, stream_jsonl(nli_path), float(threshold["threshold"]))
    for record in records:
        record["split"] = args.split
    output = cache / f"records_{args.split}_{args.model}.json"
    document = {"split": args.split, "model": args.model, "gate_threshold": threshold["threshold"],
                "retrieval_sha256": sha256_file(retrieval_path), "nli_sha256": sha256_file(nli_path),
                "gate_sha256": sha256_file(gate_path), "threshold_sha256": sha256_file(threshold_path),
                "records": records}
    with output.open("x", encoding="utf-8") as stream:
        json.dump(document, stream)
    print(f"Wrote {len(records)} claim records to {output}")


if __name__ == "__main__":
    main()
