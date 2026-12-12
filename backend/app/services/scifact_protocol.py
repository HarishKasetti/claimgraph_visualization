"""Split-safe claim decisions for the SciFact evaluation.

These functions consume real retrieved, gated paper/window predictions. They
do not retrieve papers or invent evidence labels for unannotated abstracts.
The geometry comparator is diagnostic; the evidence vote is the product
decision. Mixed predictions map to NEI for SciFact's three-class metric and
remain separately counted by callers.
"""
import math
from collections import defaultdict

import numpy as np
from sklearn.metrics import f1_score

from app.services.geometry import distances
from app.services.scifact_eval import LABELS, fit_calibrator


def paper_stances(windows, threshold):
    """Keep the strongest support and opposition per distinct paper."""
    papers = defaultdict(dict)
    for row in windows:
        if not row.get("doc_id"):
            raise ValueError("Every evidence window needs a paper id")
        probabilities = row["probabilities"]
        for label in ("support", "oppose"):
            probability = float(probabilities[label])
            if not math.isfinite(probability) or not 0 <= probability <= 1:
                raise ValueError("Stance probabilities must be finite and in [0, 1]")
            if probability >= threshold:
                papers[str(row["doc_id"])][label] = max(
                    probability, papers[str(row["doc_id"])].get(label, 0.0)
                )
    return dict(papers)


def evidence_vote(windows, threshold, min_papers, *, min_relevant_chunks=1):
    if not 0 <= threshold <= 1 or min_papers < 1 or min_relevant_chunks < 1:
        raise ValueError("Invalid vote settings")
    # SciFact contributes one abstract/chunk per retrieved paper. Distinct
    # paper ids prevent overlapping sentence windows inflating this count.
    if len({str(row["doc_id"]) for row in windows}) < min_relevant_chunks:
        return "NOT_ENOUGH_INFO"
    papers = paper_stances(windows, threshold)
    support = {paper for paper, labels in papers.items() if "support" in labels}
    oppose = {paper for paper, labels in papers.items() if "oppose" in labels}
    if support and oppose:
        return "MIXED" if len(support | oppose) >= 2 else "NOT_ENOUGH_INFO"
    if len(support) >= min_papers:
        return "SUPPORT"
    if len(oppose) >= min_papers:
        return "CONTRADICT"
    return "NOT_ENOUGH_INFO"


def geometry_vote(query, groups, *, min_points, max_components, margin):
    """Compare a query to per-stance planes, returning no distance for missing classes."""
    if margin < 0:
        raise ValueError("margin must be nonnegative")
    summary = distances(query, groups, min_points=min_points, max_components=max_components)
    available = {label: detail["distance"] for label, detail in summary.items() if detail["distance"] is not None}
    if not available:
        return "NOT_ENOUGH_INFO", summary
    if "support" in available and "oppose" in available and abs(available["support"] - available["oppose"]) <= margin:
        return "MIXED", summary
    nearest = min(available, key=available.get)
    return {"support": "SUPPORT", "oppose": "CONTRADICT", "neutral": "NOT_ENOUGH_INFO"}[nearest], summary


def scifact_label(verdict):
    if verdict == "MIXED":
        return "NOT_ENOUGH_INFO"
    if verdict not in LABELS:
        raise ValueError(f"Unknown verdict: {verdict}")
    return verdict


def tune_evidence_vote(records, thresholds, paper_counts, *, min_relevant_chunks=1):
    """Select vote settings on tuning claims, never on calibration or dev."""
    if not records or any(row.get("split") != "tuning" for row in records):
        raise ValueError("Vote selection requires tuning records only")
    if any(row.get("gold") not in LABELS for row in records):
        raise ValueError("SciFact labels must be SUPPORT, CONTRADICT or NOT_ENOUGH_INFO")
    if not thresholds or not paper_counts:
        raise ValueError("Provide a non-empty predefined validation search grid")
    gold = [row["gold"] for row in records]
    best = None
    for threshold in thresholds:
        for count in paper_counts:
            predictions = [scifact_label(evidence_vote(row["windows"], threshold, count,
                                                       min_relevant_chunks=min_relevant_chunks)) for row in records]
            f1 = f1_score(gold, predictions, labels=list(LABELS), average="macro", zero_division=0)
            candidate = (float(f1), float(threshold), int(count))
            if best is None or candidate > best:
                best = candidate
    return {"macro_f1": best[0], "stance_threshold": best[1], "min_papers": best[2],
            "min_relevant_chunks": min_relevant_chunks, "split": "tuning", "claim_count": len(records)}


def calibrate_claims(records):
    """Fit calibration from claim correctness, not gate or stance correctness."""
    if not records or any(row.get("split") != "calibration" for row in records):
        raise ValueError("Calibration requires calibration claims only")
    if any(row.get("gold") not in LABELS for row in records):
        raise ValueError("Calibration gold labels must be SciFact claim labels")
    rows = [{"split": "calibration", "score": float(row["score"]),
             "correct": scifact_label(row["verdict"]) == row["gold"]} for row in records]
    return fit_calibrator(rows)


def nli_pair_query(windows):
    """Mean pair feature supplies a query in the same space as NLI pair planes."""
    vectors = np.asarray([row["hidden_state"] for row in windows], dtype=float)
    if vectors.ndim != 2 or not len(vectors) or not np.isfinite(vectors).all():
        raise ValueError("A finite, non-empty NLI pair-feature matrix is required")
    query = vectors.mean(axis=0)
    if np.linalg.norm(query) == 0:
        raise ValueError("A zero NLI feature query has no distance")
    return query
