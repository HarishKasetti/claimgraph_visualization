"""Fail-closed guard before consuming SciFact development data."""
import json
from pathlib import Path

from app.services.scifact_eval import sha256_file


def require_frozen_protocol(cache):
    cache = Path(cache)
    selection_path = cache / "vote_tuning.json"
    try:
        selection = json.loads(selection_path.read_text(encoding="utf-8"))
        if selection["split"] != "tuning" or set(selection["records_sha256"]) != {"baseline", "scifact"}:
            raise ValueError("selection is not from both tuning models")
        for model, digest in selection["records_sha256"].items():
            if sha256_file(cache / f"records_tuning_{model}.json") != digest:
                raise ValueError("tuning records changed")
        threshold_path = cache / "gate_tuning_threshold.json"
        if sha256_file(threshold_path) != selection["threshold_sha256"]:
            raise ValueError("gate selection changed")
        threshold = json.loads(threshold_path.read_text(encoding="utf-8"))
        for key, name in (("scored_sha256", "gate_tuning_clean.csv"),
                          ("judgments_sha256", "gate_tuning_to_judge.csv"),
                          ("source_metadata_sha256", "gate_tuning.metadata.json")):
            if threshold[key] != sha256_file(cache / name):
                raise ValueError("gate-selection input changed")
        winner = selection["winner"]
        if winner not in ("baseline", "scifact"):
            raise ValueError("invalid chosen model")
        metadata = json.loads((cache / f"calibrator_{winner}.json").read_text(encoding="utf-8"))
        if (metadata["split"] != "calibration" or metadata["model"] != winner
                or metadata["selection_sha256"] != sha256_file(selection_path)
                or metadata["records_sha256"] != sha256_file(cache / f"records_calibration_{winner}.json")
                or metadata["calibrator_sha256"] != sha256_file(cache / f"calibrator_{winner}.joblib")):
            raise ValueError("calibrator provenance does not match the frozen protocol")
    except (FileNotFoundError, KeyError, json.JSONDecodeError, ValueError) as exc:
        raise ValueError(f"Dev evaluation requires a fitted, matching frozen protocol: {exc}") from exc
    return selection
