"""Fit correctness calibration on reserved calibration predictions only."""
import json
from pathlib import Path

import joblib

from app.services.scifact_eval import calibration_error, sha256_file
from app.services.scifact_protocol import calibrate_claims, evidence_vote, scifact_label

ROOT = Path(__file__).resolve().parents[2] / "eval"


def calibration_rows(document, selection):
    model = selection["winner"]
    if document["split"] != "calibration" or document["model"] != model:
        raise ValueError("Calibration records must use the selected model and reserved split")
    if (document["threshold_sha256"] != selection["threshold_sha256"]
            or document["gate_threshold"] != selection["gate_threshold"]):
        raise ValueError("Calibration records do not match the tuned relevance gate")
    if any(row.get("split") != "calibration" for row in document["records"]):
        raise ValueError("Every prediction must belong to the calibration split")
    settings = selection["models"][model]
    return [{"claim_id": row["claim_id"], "split": "calibration", "gold": row["gold"],
             "verdict": evidence_vote(row["windows"], settings["stance_threshold"], settings["min_papers"],
                                      min_relevant_chunks=settings["min_relevant_chunks"]),
             "score": row["score"]} for row in document["records"]]


def main():
    cache = ROOT / "cache"
    selection_path = cache / "vote_tuning.json"
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    if selection["split"] != "tuning":
        raise ValueError("Model selection must come from tuning")
    for model, digest in selection["records_sha256"].items():
        if sha256_file(cache / f"records_tuning_{model}.json") != digest:
            raise ValueError("Tuning predictions changed after model selection")
    threshold_path = cache / "gate_tuning_threshold.json"
    if selection["threshold_sha256"] != sha256_file(threshold_path):
        raise ValueError("Gate threshold changed after model selection")
    records_path = cache / f"records_calibration_{selection['winner']}.json"
    document = json.loads(records_path.read_text(encoding="utf-8"))
    for key, path in (("retrieval_sha256", cache / "retrieval_calibration.json"),
                      ("gate_sha256", cache / "gate_calibration.csv"),
                      ("nli_sha256", cache / f"nli_calibration_{selection['winner']}.jsonl")):
        if document[key] != sha256_file(path):
            raise ValueError("Calibration predictions changed after record creation")
    split = json.loads((ROOT / "splits.json").read_text(encoding="utf-8"))
    ids = [str(row["claim_id"]) for row in document["records"]]
    if len(ids) != len(set(ids)) or set(ids) != set(map(str, split["splits"]["calibration"])):
        raise ValueError("Calibration records do not cover exactly the reserved claims")
    rows = calibration_rows(document, selection)
    model = calibrate_claims(rows)
    probabilities = model.predict_proba([[row["score"]] for row in rows])[:, 1]
    correctness = [scifact_label(row["verdict"]) == row["gold"] for row in rows]
    metadata = {"split": "calibration", "model": selection["winner"], "claims": len(rows),
                "correct": sum(correctness), "records_sha256": sha256_file(records_path),
                "selection_sha256": sha256_file(selection_path),
                "in_sample_ece": calibration_error(probabilities, correctness),
                "warning": "Calibration split ECE is in-sample; report dev ECE separately."}
    output = cache / f"calibrator_{selection['winner']}.joblib"
    metadata_path = cache / f"calibrator_{selection['winner']}.json"
    # Exclusive creation prevents replacing an existing fitted artifact.
    with output.open("xb") as stream:
        joblib.dump(model, stream)
    metadata["calibrator_sha256"] = sha256_file(output)
    with metadata_path.open("x", encoding="utf-8") as stream:
        json.dump(metadata, stream, indent=2)
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
