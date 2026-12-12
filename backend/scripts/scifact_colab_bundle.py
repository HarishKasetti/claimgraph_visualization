"""Export the minimum files needed for Colab NLI scoring; never include secrets."""
import argparse
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from filelock import FileLock, Timeout

ROOT = Path(__file__).resolve().parents[2]


def bundle_files(root):
    required = [
        "backend/app/__init__.py", "backend/app/config.py", "backend/app/services/__init__.py",
        "backend/app/services/scifact_eval.py", "backend/app/services/scifact_freeze.py",
        "backend/scripts/__init__.py", "backend/scripts/scifact_nli.py",
        "eval/data/claims_train.jsonl", "eval/data/corpus.jsonl", "eval/splits.json",
        "eval/cache/retrieval_tuning.json", "eval/cache/retrieval_calibration.json",
    ]
    for relative in required:
        if not (root / relative).is_file():
            raise FileNotFoundError(f"Missing required input: {relative}")
    model = root / "eval" / "models" / "scifact_nli"
    for name in ("training.json", "config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json"):
        if not (model / name).is_file():
            raise FileNotFoundError(f"Missing fine-tuned model file: {name}")
    paths = [root / relative for relative in required]
    for name in ("training.json", "config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json",
                 "special_tokens_map.json", "spm.model", "tokenizer.model"):
        path = model / name
        if path.is_file():
            paths.append(path)
    for split in ("tuning", "calibration"):
        for kind in ("baseline", "scifact"):
            for suffix in ("jsonl", "metadata.json"):
                path = root / "eval" / "cache" / f"nli_{split}_{kind}.{suffix}"
                if path.is_file():
                    paths.append(path)
    if any(path.name == ".env" or path.suffix.lower() == ".pdf" for path in paths):
        raise ValueError("Secrets and uploaded papers are not included")
    return paths


def dev_bundle_files(root):
    from app.services.scifact_freeze import require_frozen_protocol

    cache = root / "eval" / "cache"
    selection = require_frozen_protocol(cache)
    winner = selection["winner"]
    required = [
        "backend/app/__init__.py", "backend/app/config.py", "backend/app/services/__init__.py",
        "backend/app/services/scifact_eval.py", "backend/app/services/scifact_freeze.py",
        "backend/scripts/__init__.py", "backend/scripts/scifact_nli.py", "backend/scripts/scifact_gate.py",
        "eval/data/claims_train.jsonl", "eval/data/claims_dev.jsonl", "eval/data/corpus.jsonl", "eval/splits.json",
        "eval/cache/retrieval_dev.json", "eval/cache/gate_tuning_clean.csv", "eval/cache/gate_tuning_to_judge.csv",
        "eval/cache/gate_tuning.metadata.json", "eval/cache/gate_tuning_threshold.json", "eval/cache/vote_tuning.json",
        "eval/cache/records_tuning_baseline.json", "eval/cache/records_tuning_scifact.json",
        f"eval/cache/records_calibration_{winner}.json", f"eval/cache/calibrator_{winner}.json",
        f"eval/cache/calibrator_{winner}.joblib", "eval/cache/nli_tuning_baseline.metadata.json",
        "eval/cache/nli_tuning_scifact.metadata.json",
    ]
    paths = [root / relative for relative in required]
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"Missing required dev input: {path.relative_to(root)}")
    model = root / "eval" / "models" / "scifact_nli"
    for name in ("training.json", "config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json",
                 "special_tokens_map.json", "spm.model", "tokenizer.model"):
        path = model / name
        if path.is_file():
            paths.append(path)
    for name in ("training.json", "config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json"):
        if not (model / name).is_file():
            raise FileNotFoundError(f"Missing fine-tuned model file: {name}")
    return paths


def export(destination, phase="tuning"):
    cache = ROOT / "eval" / "cache"
    locks = [FileLock(str(cache / f"nli_{split}_{kind}.lock"), timeout=0)
             for split in ("tuning", "calibration", "dev") for kind in ("baseline", "scifact")]
    if phase == "dev":
        locks.append(FileLock(str(cache / "gate_dev.lock"), timeout=0))
    acquired = []
    try:
        for lock in locks:
            lock.acquire()
            acquired.append(lock)
        files = dev_bundle_files(ROOT) if phase == "dev" else bundle_files(ROOT)
        destination = Path(destination).resolve()
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("xb") as stream, ZipFile(stream, "w", compression=ZIP_DEFLATED, compresslevel=1) as archive:
            for path in files:
                archive.write(path, path.relative_to(ROOT).as_posix())
            archive.writestr("colab_bundle_manifest.json", json.dumps({"files": [p.relative_to(ROOT).as_posix() for p in files]}, indent=2))
        print(f"Created {destination}")
    except Timeout as exc:
        raise SystemExit("An NLI scoring run is active. Stop it cleanly before exporting its checkpoint.") from exc
    finally:
        for lock in reversed(acquired):
            lock.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=["tuning", "dev"], default="tuning")
    parser.add_argument("--output")
    args = parser.parse_args()
    output = args.output or str(ROOT / "eval" / ("colab_scifact_dev_input.zip" if args.phase == "dev" else "colab_scifact_input.zip"))
    export(output, args.phase)


if __name__ == "__main__":
    main()
