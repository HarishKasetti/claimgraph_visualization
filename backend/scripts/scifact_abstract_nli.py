"""Score retrieved tuning or calibration abstracts with the fine-tuned NLI model.

This command intentionally cannot access dev or external test claims.
"""
import argparse
import json
from pathlib import Path

from filelock import FileLock

from app.services.scifact_eval import read_jsonl, sha256_file
from scripts.scifact_nli import NLIPredictor

ROOT = Path(__file__).resolve().parents[2] / "eval"


def abstract_pairs(claims, retrieved, docs):
    pairs = []
    for claim in claims:
        claim_id = str(claim["id"])
        if claim_id not in retrieved:
            raise ValueError(f"Missing retrieval results for {claim_id}")
        for doc_id in map(str, retrieved[claim_id]):
            if doc_id not in docs:
                raise ValueError(f"Missing corpus document {doc_id}")
            sentences = docs[doc_id]["abstract"]
            pairs.append({"claim_id": claim_id, "doc_id": doc_id, "claim": claim["claim"],
                          "text": " ".join(sentences), "sentences": list(range(len(sentences)))})
    return pairs


def run(split):
    from app.config import Settings

    manifest_path = ROOT / "splits.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    train_path, corpus_path = ROOT / "data" / "claims_train.jsonl", ROOT / "data" / "corpus.jsonl"
    if sha256_file(train_path) != manifest["train_sha256"] or sha256_file(corpus_path) != manifest["corpus_sha256"]:
        raise ValueError("Data does not match the recorded split")
    retrieval_path = ROOT / "cache" / f"retrieval_{split}.json"
    retrieved = json.loads(retrieval_path.read_text(encoding="utf-8"))
    if retrieved["split"] != split or retrieved["corpus"]["corpus_sha256"] != manifest["corpus_sha256"]:
        raise ValueError("Retrieval provenance mismatch")
    selected = set(manifest["splits"][split])
    claims = [claim for claim in read_jsonl(train_path) if claim["id"] in selected]
    if len(claims) != len(selected) or set(retrieved["results"]) != {str(claim["id"]) for claim in claims}:
        raise ValueError("Retrieval does not cover the selected split")
    docs = {str(doc["doc_id"]): doc for doc in read_jsonl(corpus_path)}
    pairs = abstract_pairs(claims, retrieved["results"], docs)
    settings = Settings()
    model = ROOT / "models" / "scifact_nli"
    training = json.loads((model / "training.json").read_text(encoding="utf-8"))
    if training["split_sha256"] != sha256_file(manifest_path) or training["base_model"] != settings.nli_model:
        raise ValueError("Fine-tuned model provenance mismatch")
    metadata = {"split": split, "split_sha256": sha256_file(manifest_path),
                "retrieval_sha256": sha256_file(retrieval_path),
                "weights_sha256": sha256_file(model / "model.safetensors"),
                "max_length": settings.scifact_train_max_length, "context": "full_abstract_truncated",
                "pair_count": len(pairs)}
    output = ROOT / "cache" / f"abstract_nli_{split}_scifact.jsonl"
    meta = output.with_suffix(".metadata.json")
    with FileLock(str(output) + ".lock", timeout=0):
        completed = 0
        if output.exists():
            if not meta.exists() or json.loads(meta.read_text(encoding="utf-8")) != metadata:
                raise ValueError("Existing scores have different provenance")
            with output.open(encoding="utf-8") as stream:
                for line in stream:
                    row = json.loads(line)
                    if completed >= len(pairs) or (row["claim_id"], row["doc_id"]) != (
                            pairs[completed]["claim_id"], pairs[completed]["doc_id"]):
                        raise ValueError("Existing scores have inconsistent pair order")
                    completed += 1
        else:
            meta.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        if completed == len(pairs):
            print(f"All {completed} pairs already scored")
            return
        predictor = NLIPredictor(str(model), settings.scifact_train_max_length, settings.scifact_train_batch_size)
        with output.open("a", encoding="utf-8") as stream:
            for index, pair in enumerate(pairs[completed:], start=completed + 1):
                prediction = predictor(pair["claim"], [pair["text"]])[0]
                row = {"claim_id": pair["claim_id"], "doc_id": pair["doc_id"],
                       "windows": [{"sentences": pair["sentences"], **prediction}]}
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                stream.flush()
                print(f"Scored {index}/{len(pairs)} claim-paper pairs", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", required=True, choices=["tuning", "calibration"])
    run(parser.parse_args().split)


if __name__ == "__main__":
    main()
