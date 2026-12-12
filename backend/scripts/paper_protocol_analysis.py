"""Report the pre-specified tuning-only single-source and strict policies."""
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

from app.services.scifact_protocol import evidence_vote, scifact_label

ROOT = Path(__file__).resolve().parents[2] / "eval"
LABELS = ("SUPPORT", "CONTRADICT", "NOT_ENOUGH_INFO")
OUTCOMES = (*LABELS, "MIXED")
BOOTSTRAPS = 2000
SEED = 42


def statistics(gold, predicted):
    gold = np.asarray(gold)
    predicted = np.asarray(predicted)
    mapped = np.asarray([scifact_label(value) for value in predicted])
    result = {"macro_f1": float(f1_score(gold, mapped, labels=list(LABELS), average="macro", zero_division=0)),
              "coverage": float(np.mean(np.isin(predicted, ["SUPPORT", "CONTRADICT"]))),
              "mixed_rate": float(np.mean(predicted == "MIXED")),
              "insufficient_rate": float(np.mean(predicted == "NOT_ENOUGH_INFO"))}
    for label in LABELS:
        mask = predicted == label
        result[f"precision_{label.lower()}"] = float(np.mean(gold[mask] == label)) if np.any(mask) else None
    for truth in LABELS:
        for outcome in OUTCOMES:
            result[f"confusion_{truth}_{outcome}"] = int(np.sum((gold == truth) & (predicted == outcome)))
    return result


def interval(values):
    valid = [value for value in values if value is not None]
    if not valid:
        return None
    return [float(value) for value in np.percentile(valid, [2.5, 97.5])]


def paired_reports(gold, left, right, samples=BOOTSTRAPS, seed=SEED):
    if not gold or len(gold) != len(left) or len(gold) != len(right):
        raise ValueError("Paired inputs must have the same non-zero length")
    gold, left, right = list(gold), list(left), list(right)
    left_stats, right_stats = statistics(gold, left), statistics(gold, right)
    distributions = {key: {"left": [], "right": [], "difference": []} for key in left_stats}
    rng = np.random.default_rng(seed)
    for _ in range(samples):
        indices = rng.integers(0, len(gold), size=len(gold))
        g = [gold[i] for i in indices]
        a = statistics(g, [left[i] for i in indices])
        b = statistics(g, [right[i] for i in indices])
        for key in distributions:
            distributions[key]["left"].append(a[key])
            distributions[key]["right"].append(b[key])
            distributions[key]["difference"].append(None if a[key] is None or b[key] is None else b[key] - a[key])
    return {key: {"baseline": left_stats[key], "candidate": right_stats[key],
                  "baseline_ci": interval(values["left"]), "candidate_ci": interval(values["right"]),
                  "difference_ci": interval(values["difference"]),
                  "undefined_resamples": sum(value is None for value in values["difference"])}
            for key, values in distributions.items()}


def main():
    docs = {name: json.loads((ROOT / "cache" / f"records_tuning_{name}.json").read_text(encoding="utf-8"))
            for name in ("baseline", "scifact")}
    if any(doc["split"] != "tuning" or doc["model"] != name for name, doc in docs.items()):
        raise ValueError("Only explicitly marked tuning records may be analyzed")
    records = {name: doc["records"] for name, doc in docs.items()}
    if [(r["claim_id"], r["gold"]) for r in records["baseline"]] != [(r["claim_id"], r["gold"]) for r in records["scifact"]]:
        raise ValueError("Models must use identical claims and labels")
    if (docs["baseline"]["gate_threshold"], docs["baseline"]["threshold_sha256"]) != (docs["scifact"]["gate_threshold"], docs["scifact"]["threshold_sha256"]):
        raise ValueError("Models must use the same relevance gate")
    selection = json.loads((ROOT / "cache" / "vote_tuning.json").read_text(encoding="utf-8"))
    output = {"split": "tuning", "n_claims": len(records["baseline"]), "bootstrap_samples": BOOTSTRAPS,
              "seed": SEED, "label_mapping": "MIXED maps to NOT_ENOUGH_INFO for macro-F1 only",
              "warning": "Existing thresholds were selected on this tuning set; estimates are exploratory.", "policies": {}}
    gold = [r["gold"] for r in records["baseline"]]
    for min_units in (1, 3):
        predictions = {}
        for name in ("baseline", "scifact"):
            threshold = selection["models"][name]["stance_threshold"]
            predictions[name] = [evidence_vote(row["windows"], threshold, 1, min_relevant_chunks=min_units)
                                 for row in records[name]]
        comparisons = paired_reports(gold, predictions["baseline"], predictions["scifact"])
        difference = comparisons["macro_f1"]["candidate"] - comparisons["macro_f1"]["baseline"]
        ci = comparisons["macro_f1"]["difference_ci"]
        precision = [comparisons[f"precision_{label}"]["candidate"] for label in ("support", "contradict")]
        select = difference >= 0.05 and ci[0] > 0 and all(value is not None and value >= 0.8 for value in precision)
        output["policies"][str(min_units)] = {"min_papers": 1, "min_relevant_units": min_units,
              "thresholds": {name: selection["models"][name]["stance_threshold"] for name in predictions},
              "results": comparisons, "select_candidate": select}
    path = ROOT / "paper_protocol_tuning.json"
    with path.open("x", encoding="utf-8") as stream:
        json.dump(output, stream, indent=2)
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
