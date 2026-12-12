"""Choose a gate on blinded tuning judgments, with sampling weights.

Unreviewed examples remain unjudged. This is a judged-sample estimate, not
an assertion that SciFact's unannotated retrieved papers are irrelevant.
"""
import csv
import json
import math
from pathlib import Path

from app.services.scifact_eval import sha256_file
from scripts.scifact_gate_sample import sample_unjudged

ROOT = Path(__file__).resolve().parents[2] / "eval" / "cache"


def tune_judged_candidates(scored, annotations):
    """Join blinded judgments to scores and maximize sampling-weighted F1."""
    by_key = {}
    for row in scored:
        key = (str(row["claim_id"]), str(row["doc_id"]))
        if key in by_key:
            raise ValueError(f"Duplicate scored candidate {key}")
        label = row["relevant"].strip().lower()
        if label not in ("", "true"):
            raise ValueError("Original scored candidates may contain only positives or unknowns")
        value = float(row["score"])
        if not math.isfinite(value):
            raise ValueError("Candidate scores must be finite")
        by_key[key] = row
    sampled = sample_unjudged(scored, min(120, sum(not row["relevant"].strip() for row in scored)))
    sample_keys = {(str(row["claim_id"]), str(row["doc_id"])) for row in sampled}
    annotations_by_key = {}
    for row in annotations:
        key = (str(row["claim_id"]), str(row["doc_id"]))
        if key in annotations_by_key or key not in sample_keys:
            raise ValueError("Judgments must match the sampled candidates without duplicates")
        source = by_key[key]
        if any(row[field] != source[field] for field in ("claim", "title", "abstract")):
            raise ValueError("Judgment text differs from the scored candidate")
        label = row["relevant"].strip().lower()
        if label not in ("", "true", "false"):
            raise ValueError("Relevance must be true, false or blank")
        annotations_by_key[key] = label
    if set(annotations_by_key) != sample_keys:
        raise ValueError("Judgment file must contain the complete original sample")
    known = [(float(row["score"]), True, 1.0) for row in scored if row["relevant"].strip().lower() == "true"]
    unjudged_count = sum(not row["relevant"].strip() for row in scored)
    weight = unjudged_count / len(sampled)
    known.extend((float(by_key[key]["score"]), label == "true", weight)
                 for key, label in annotations_by_key.items() if label)
    counts = {"annotated_positives": sum(row["relevant"].strip().lower() == "true" for row in scored),
              "sample_size": len(sampled), "sample_true": sum(x == "true" for x in annotations_by_key.values()),
              "sample_false": sum(x == "false" for x in annotations_by_key.values()),
              "sample_unknown": sum(not x for x in annotations_by_key.values()),
              "unjudged_population": unjudged_count}
    if counts["sample_true"] + counts["sample_false"] == 0 or counts["sample_false"] == 0:
        raise ValueError("Sample needs relevance judgments including confirmed negatives")
    best = None
    for threshold in sorted({score for score, _, _ in known}):
        tp = sum(w for score, label, w in known if score >= threshold and label)
        fp = sum(w for score, label, w in known if score >= threshold and not label)
        fn = sum(w for score, label, w in known if score < threshold and label)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        candidate = (f1, recall, threshold, precision)
        if best is None or candidate > best:
            best = candidate
    return {"threshold": best[2], "weighted_f1": best[0], "weighted_precision": best[3],
            "weighted_recall": best[1], "counts": counts,
            "limitations": "Weighted judged-sample estimate; blank judgments are excluded and may introduce bias."}


def main():
    scored_path = ROOT / "gate_tuning_clean.csv"
    sample_path = ROOT / "gate_tuning_to_judge.csv"
    with scored_path.open(encoding="utf-8", newline="") as stream:
        scored = list(csv.DictReader(stream))
    with sample_path.open(encoding="utf-8", newline="") as stream:
        sample = list(csv.DictReader(stream))
    result = tune_judged_candidates(scored, sample)
    result["scored_sha256"] = sha256_file(scored_path)
    result["judgments_sha256"] = sha256_file(sample_path)
    result["source_metadata_sha256"] = sha256_file(ROOT / "gate_tuning.metadata.json")
    path = ROOT / "gate_tuning_threshold.json"
    with path.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps(result, indent=2))
    print(f"Saved threshold to {path}")


if __name__ == "__main__":
    main()
