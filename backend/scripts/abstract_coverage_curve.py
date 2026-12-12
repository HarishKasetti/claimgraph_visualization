"""Exploratory tuning-only coverage/precision curves, without model selection."""
import json

import numpy as np

from app.services.scifact_protocol import evidence_vote, paper_stances
from scripts.abstract_tuning_report import abstract_records
from scripts.paper_protocol_analysis import ROOT
from scripts.scifact_records import stream_jsonl


def curve_point(records, threshold, minimum, samples=2000, seed=42):
    gold = np.asarray([row["gold"] for row in records])
    predictions = np.asarray([evidence_vote(row["windows"], threshold, 1, min_relevant_chunks=minimum)
                              for row in records])
    tiers = []
    for row, verdict in zip(records, predictions):
        label = {"SUPPORT": "support", "CONTRADICT": "oppose"}.get(verdict)
        count = sum(label in labels for labels in paper_stances(row["windows"], threshold).values()) if label else 0
        tiers.append("corroborated" if count >= 2 else "single_source" if count == 1 else "not_applicable")
    tiers = np.asarray(tiers)
    def metrics(indices):
        g, p, t = gold[indices], predictions[indices], tiers[indices]
        result = {"coverage": float(np.mean(np.isin(p, ["SUPPORT", "CONTRADICT"]))),
                  "mixed_rate": float(np.mean(p == "MIXED")),
                  "insufficient_rate": float(np.mean(p == "NOT_ENOUGH_INFO")),
                  "single_source_rate": float(np.mean(t == "single_source")),
                  "corroborated_rate": float(np.mean(t == "corroborated"))}
        for label in ("SUPPORT", "CONTRADICT", "NOT_ENOUGH_INFO"):
            mask = p == label
            result[f"precision_{label.lower()}"] = float(np.mean(g[mask] == label)) if np.any(mask) else None
        return result
    observed = metrics(np.arange(len(records)))
    rng = np.random.default_rng(seed)
    draws = [metrics(rng.integers(0, len(records), len(records))) for _ in range(samples)]
    return {key: {"estimate": value,
                  "ci95": list(map(float, np.percentile(valid, [2.5, 97.5]))) if valid else None,
                  "undefined_resamples": samples - len(valid)}
            for key, value in observed.items() for valid in [[x[key] for x in draws if x[key] is not None]]}


def main():
    cache = ROOT / "cache"
    existing = json.loads((cache / "records_tuning_scifact.json").read_text(encoding="utf-8"))
    retrieval = json.loads((cache / "retrieval_tuning.json").read_text(encoding="utf-8"))
    metadata = json.loads((cache / "abstract_nli_tuning_scifact.metadata.json").read_text(encoding="utf-8"))
    if existing["split"] != "tuning" or retrieval["split"] != "tuning" or metadata["split"] != "tuning":
        raise ValueError("Only tuning data is allowed")
    expected = {(str(claim), str(doc)) for claim, docs in retrieval["results"].items() for doc in docs}
    records = abstract_records(existing["records"], stream_jsonl(cache / "abstract_nli_tuning_scifact.jsonl"), expected)
    report = {"note": "Exploratory grid specified after inspecting preliminary results; no model selection.",
              "split": "tuning", "samples": 2000, "seed": 42, "policies": {}}
    for minimum in (1, 3):
        report["policies"][str(minimum)] = {str(t): curve_point(records, t, minimum)
                                               for t in (0.4, 0.5, 0.6, 0.7, 0.8, 0.9)}
    output = ROOT / "abstract_coverage_curve.json"
    with output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
