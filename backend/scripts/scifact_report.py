"""Report a frozen full-dev SciFact comparison without treating unknowns as negatives."""
import argparse
import csv
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import f1_score

from app.services.scifact_eval import (
    calibration_error,
    classification_metrics,
    read_jsonl,
    sha256_file,
)
from app.services.scifact_freeze import require_frozen_protocol
from app.services.scifact_protocol import (
    evidence_vote,
    geometry_vote,
    nli_pair_query,
    scifact_label,
)

ROOT = Path(__file__).resolve().parents[2] / "eval"


def gate_report(claims, gate_rows, threshold):
    """Evidence recall includes unretrieved gold; unannotated papers remain unknown."""
    positives = {(str(claim["id"]), str(doc)) for claim in claims for doc in claim["evidence"]}
    accepted = {(str(row["claim_id"]), str(row["doc_id"])) for row in gate_rows
                if float(row["score"]) >= threshold}
    tp = len(positives & accepted)
    return {"gold_documents": len(positives), "accepted_annotated_evidence": tp,
            "recall": tp / len(positives) if positives else None,
            "precision": None, "accepted_unjudged": len(accepted - positives),
            "note": "Precision is unavailable: non-annotated candidates are not confirmed negatives."}


def compare_records(records, claims, query_vectors, document_vectors, vote_settings, geometry_settings):
    gold, methods, confidences, stance_gold, stance_predictions = [], {
        "evidence_vote": [], "specter_planes": [], "nli_pair_planes": []}, [], [], []
    for record in records:
        claim_id = str(record["claim_id"])
        claim = claims[claim_id]
        gold.append(record["gold"])
        windows = record["windows"]
        verdict = evidence_vote(windows, vote_settings["stance_threshold"], vote_settings["min_papers"],
                                min_relevant_chunks=vote_settings["min_relevant_chunks"])
        methods["evidence_vote"].append(verdict)
        confidences.append(float(record["score"]))
        groups = {label: [] for label in ("support", "oppose", "neutral")}
        pair_groups = {label: [] for label in groups}
        for window in windows:
            label = max(window["probabilities"], key=window["probabilities"].get)
            groups[label].append(document_vectors[str(window["doc_id"])])
            if "hidden_state" not in window:
                raise ValueError("NLI hidden states are missing; regenerate dev records")
            pair_groups[label].append(window["hidden_state"])
        kwargs = {"min_points": geometry_settings["min_points"], "max_components": geometry_settings["max_components"],
                  "margin": geometry_settings["margin"]}
        if windows:
            methods["specter_planes"].append(geometry_vote(query_vectors[claim_id], groups, **kwargs)[0])
            methods["nli_pair_planes"].append(geometry_vote(nli_pair_query(windows), pair_groups, **kwargs)[0])
        else:
            methods["specter_planes"].append("NOT_ENOUGH_INFO")
            methods["nli_pair_planes"].append("NOT_ENOUGH_INFO")
        for doc_id, annotations in claim["evidence"].items():
            labels = {item["label"] for item in annotations}
            evidence = [row for row in windows if str(row["doc_id"]) == str(doc_id)]
            if len(labels) != 1 or not evidence:
                continue
            aggregate = {label: max(row["probabilities"][label] for row in evidence)
                         for label in ("support", "oppose", "neutral")}
            predicted = max(aggregate, key=aggregate.get)
            stance_gold.append(next(iter(labels)))
            stance_predictions.append({"support": "SUPPORT", "oppose": "CONTRADICT", "neutral": "NOT_ENOUGH_INFO"}[predicted])
    comparisons = {}
    for method, predictions in methods.items():
        metrics = classification_metrics(gold, [scifact_label(prediction) for prediction in predictions])
        metrics["abstention_rate"] = predictions.count("NOT_ENOUGH_INFO") / len(predictions) if predictions else None
        metrics["mixed_evidence_rate"] = predictions.count("MIXED") / len(predictions) if predictions else None
        comparisons[method] = metrics
    stance = {"judged_papers": len(stance_gold), "neutral_gold_papers": 0,
              "support_refute_macro_f1": float(f1_score(stance_gold, stance_predictions,
                  labels=["SUPPORT", "CONTRADICT"], average="macro", zero_division=0)) if stance_gold else None,
              "three_class_macro_f1": None,
              "note": "Neutral gold stance is not annotated for unjudged retrieved papers."}
    return comparisons, stance, confidences, gold, [scifact_label(value) for value in methods["evidence_vote"]]


def main():
    from app.config import Settings

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=["baseline", "scifact"])
    args = parser.parse_args()
    cache = ROOT / "cache"
    selection = require_frozen_protocol(cache)
    model = args.model
    records_path = cache / f"records_dev_{model}.json"
    document = json.loads(records_path.read_text(encoding="utf-8"))
    retrieval_path = cache / "retrieval_dev.json"
    gate_path = cache / "gate_dev.csv"
    nli_path = cache / f"nli_dev_{model}.jsonl"
    threshold_path = cache / "gate_tuning_threshold.json"
    for key, path in (("retrieval_sha256", retrieval_path), ("gate_sha256", gate_path),
                      ("nli_sha256", nli_path), ("threshold_sha256", threshold_path)):
        if document[key] != sha256_file(path):
            raise ValueError("Evaluation inputs changed after record creation")
    retrieval = json.loads(retrieval_path.read_text(encoding="utf-8"))
    claims = read_jsonl(ROOT / "data" / "claims_dev.jsonl")
    record_ids = [str(record["claim_id"]) for record in document["records"]]
    if (document["split"] != "dev" or document["model"] != model
            or len(record_ids) != len(set(record_ids))
            or set(record_ids) != {str(claim["id"]) for claim in claims}):
        raise ValueError("Report requires the full development split")
    query_vectors = retrieval.get("query_vectors", {})
    with np.load(cache / "corpus.npz", allow_pickle=False) as index:
        document_vectors = dict(zip(index["ids"].tolist(), index["vectors"]))
    with gate_path.open(encoding="utf-8", newline="") as stream:
        gate_rows = list(csv.DictReader(stream))
    settings = Settings()
    geometry_settings = {"min_points": settings.min_plane_points, "max_components": settings.max_plane_components,
                         "margin": settings.ambiguity_margin}
    comparisons, stance, scores, gold, evidence_predictions = compare_records(
        document["records"], {str(claim["id"]): claim for claim in claims}, query_vectors,
        document_vectors, selection["models"][model], geometry_settings)
    result = {"model": model, "dev_claims": len(claims), "retrieval": retrieval["metrics"],
              "relevance_gate": gate_report(claims, gate_rows, document["gate_threshold"]),
              "stance": stance, "comparisons": comparisons, "geometry_settings": geometry_settings,
              "calibration_error": None}
    if model == selection["winner"]:
        calibrator = joblib.load(cache / f"calibrator_{model}.joblib")
        probabilities = calibrator.predict_proba(np.asarray(scores).reshape(-1, 1))[:, list(calibrator.classes_).index(True)]
        result["calibration_error"] = calibration_error(probabilities, [a == b for a, b in zip(gold, evidence_predictions)])
    print(json.dumps(result, indent=2))
    output = cache / f"report_dev_{model}.json"
    with output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)


if __name__ == "__main__":
    main()
