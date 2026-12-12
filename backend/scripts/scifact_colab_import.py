"""Safely import one completed Colab NLI output with provenance and prefix checks."""
import argparse
import json
import os
import tempfile
from pathlib import Path
from zipfile import ZipFile

from filelock import FileLock, Timeout

from app.services.scifact_eval import read_jsonl, sha256_file
from scripts.scifact_nli import candidate_pairs, portable_metadata

ROOT = Path(__file__).resolve().parents[2] / "eval"


def validate_rows(lines, expected):
    count = 0
    for line in lines:
        row = json.loads(line)
        if count >= len(expected) or (row["claim_id"], row["doc_id"]) != expected[count]:
            raise ValueError("Output rows do not match the expected retrieval order")
        count += 1
    return count


def main():
    from app.config import Settings

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--split", required=True, choices=["tuning", "calibration", "dev"])
    parser.add_argument("--model", required=True, choices=["baseline", "scifact"])
    args = parser.parse_args()
    settings = Settings()
    cache = ROOT / "cache"
    name = f"nli_{args.split}_{args.model}"
    manifest = json.loads((ROOT / "splits.json").read_text(encoding="utf-8"))
    if (manifest["train_sha256"] != sha256_file(ROOT / "data" / "claims_train.jsonl")
            or manifest["corpus_sha256"] != sha256_file(ROOT / "data" / "corpus.jsonl")):
        raise ValueError("Local data differs from the original split")
    retrieval_path = cache / f"retrieval_{args.split}.json"
    retrieval = json.loads(retrieval_path.read_text(encoding="utf-8"))
    if args.split == "dev":
        from app.services.scifact_freeze import require_frozen_protocol

        require_frozen_protocol(cache)
        dev_path = ROOT / "data" / "claims_dev.jsonl"
        if retrieval.get("claims_sha256") != sha256_file(dev_path):
            raise ValueError("Dev claims differ from the frozen retrieval")
        claims = read_jsonl(dev_path)
    else:
        selected = set(manifest["splits"][args.split])
        claims = [c for c in read_jsonl(ROOT / "data" / "claims_train.jsonl") if c["id"] in selected]
    if retrieval["split"] != args.split or set(retrieval["results"]) != {str(claim["id"]) for claim in claims}:
        raise ValueError("Retrieval does not cover the selected claims")
    docs = {str(doc["doc_id"]): doc for doc in read_jsonl(ROOT / "data" / "corpus.jsonl")}
    pairs = candidate_pairs(claims, retrieval["results"], docs)
    expected = [(pair["claim_id"], pair["doc_id"]) for pair in pairs]
    model_dir = ROOT / "models" / "scifact_nli"
    if args.model == "scifact":
        training = json.loads((model_dir / "training.json").read_text(encoding="utf-8"))
        if training["split_sha256"] != sha256_file(ROOT / "splits.json") or training["base_model"] != settings.nli_model:
            raise ValueError("Fine-tuned model does not match the local split")
    wanted = {"split": args.split, "split_sha256": sha256_file(ROOT / "splits.json"),
              "retrieval_sha256": sha256_file(retrieval_path),
              "model": "scifact_nli" if args.model == "scifact" else settings.nli_model,
              "weights_sha256": sha256_file(model_dir / "model.safetensors") if args.model == "scifact" else None,
              "max_length": settings.scifact_train_max_length, "window_size": 2, "pair_count": len(expected)}
    try:
        with FileLock(str(cache / f"{name}.lock"), timeout=0), ZipFile(args.input) as archive:
                if set(archive.namelist()) != {f"{name}.jsonl", f"{name}.metadata.json"}:
                    raise ValueError("Archive must contain only the selected scoring data and metadata")
                metadata = json.loads(archive.read(f"{name}.metadata.json"))
                if portable_metadata(metadata) != wanted:
                    raise ValueError("Colab metadata does not match the local inputs or model")
                with tempfile.NamedTemporaryFile(dir=cache, prefix="colab_import_", suffix=".tmp", delete=False) as temporary:
                    temporary_path = Path(temporary.name)
                    with archive.open(f"{name}.jsonl") as source:
                        while block := source.read(1024 * 1024):
                            temporary.write(block)
                try:
                    with temporary_path.open(encoding="utf-8") as stream:
                        count = validate_rows(stream, expected)
                    if count != len(expected):
                        raise ValueError(f"Colab scoring is incomplete: {count}/{len(expected)}")
                    destination = cache / f"{name}.jsonl"
                    local_metadata = cache / f"{name}.metadata.json"
                    if local_metadata.exists() and portable_metadata(json.loads(local_metadata.read_text(encoding="utf-8"))) != wanted:
                        raise ValueError("Existing local scoring metadata conflicts")
                    if destination.exists():
                        with destination.open(encoding="utf-8") as local, temporary_path.open(encoding="utf-8") as incoming:
                            for line in local:
                                if json.loads(line) != json.loads(incoming.readline()):
                                    raise ValueError("Local progress differs from Colab; existing file was preserved")
                    if not local_metadata.exists():
                        local_metadata.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
                    os.replace(temporary_path, destination)
                    print(f"Imported {count} verified pairs to {destination}")
                finally:
                    temporary_path.unlink(missing_ok=True)
    except Timeout as exc:
        raise SystemExit("Stop the matching local scoring run before importing.") from exc


if __name__ == "__main__":
    main()
