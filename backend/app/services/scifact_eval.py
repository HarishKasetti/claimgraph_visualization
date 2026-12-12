"""Data and metric primitives for an auditable SciFact evaluation.

This module deliberately does not load the dev split when making training splits.
Unannotated documents are not assumed to be irrelevant.
"""
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

LABELS = ("SUPPORT", "CONTRADICT", "NOT_ENOUGH_INFO")


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def claim_label(claim):
    labels = {item["label"] for items in claim["evidence"].values() for item in items}
    if not labels:
        return "NOT_ENOUGH_INFO"
    if len(labels) != 1:
        return "MIXED"
    return next(iter(labels))


def make_splits(claims, seed=42):
    """Keep identical claim texts together and stratify where possible."""
    groups = defaultdict(list)
    for claim in claims:
        groups[" ".join(claim["claim"].casefold().split())].append(claim)
    keys = sorted(groups)
    labels = [claim_label(groups[key][0]) for key in keys]
    train, rest = train_test_split(keys, test_size=0.30, random_state=seed, stratify=labels)
    rest_labels = [claim_label(groups[key][0]) for key in rest]
    tuning, calibration = train_test_split(
        rest, test_size=0.50, random_state=seed, stratify=rest_labels
    )
    return {
        name: sorted(item["id"] for key in subset for item in groups[key])
        for name, subset in (("train", train), ("tuning", tuning), ("calibration", calibration))
    }


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def retrieval_metrics(claims, retrieved, k):
    eligible = hits = found = gold_count = 0
    for claim in claims:
        gold = set(map(str, claim["evidence"]))
        if not gold:
            continue
        eligible += 1
        selected = set(map(str, retrieved.get(claim["id"], [])[:k]))
        overlap = gold & selected
        hits += bool(overlap)
        found += len(overlap)
        gold_count += len(gold)
    return {"k": k, "eligible_claims": eligible, "gold_documents": gold_count,
            "hit_rate": hits / eligible if eligible else None,
            "recall": found / gold_count if gold_count else None}


def classification_metrics(gold, predictions):
    if len(gold) != len(predictions):
        raise ValueError("gold and predictions must have the same length")
    unknown = (set(gold) | set(predictions)) - set(LABELS) - {"MIXED"}
    if unknown:
        raise ValueError(f"unknown labels: {sorted(unknown)}")
    labels = list(LABELS) + (["MIXED"] if "MIXED" in gold or "MIXED" in predictions else [])
    return {"count": len(gold), "labels": labels,
            "macro_f1": float(f1_score(gold, predictions, labels=labels, average="macro", zero_division=0)),
            "abstention_rate": predictions.count("NOT_ENOUGH_INFO") / len(predictions) if predictions else None}


def calibration_error(probabilities, correctness, bins=10):
    probabilities = np.asarray(probabilities, dtype=float)
    correctness = np.asarray(correctness, dtype=float)
    if probabilities.shape != correctness.shape or np.any((probabilities < 0) | (probabilities > 1)):
        raise ValueError("invalid calibration inputs")
    if not len(probabilities):
        return None
    indices = np.minimum((probabilities * bins).astype(int), bins - 1)
    return float(sum(np.mean(indices == i) * abs(np.mean(probabilities[indices == i]) - np.mean(correctness[indices == i]))
                     for i in range(bins) if np.any(indices == i)))


def exact_retrieve(query_vectors, corpus_vectors, document_ids, k):
    """Cosine top-k against the complete provided corpus, without gold injection."""
    queries = np.asarray(query_vectors, dtype=float)
    corpus = np.asarray(corpus_vectors, dtype=float)
    if corpus.ndim != 2 or queries.ndim != 2 or corpus.shape[0] != len(document_ids):
        raise ValueError("invalid retrieval inputs")
    if np.any(np.linalg.norm(corpus, axis=1) == 0) or np.any(np.linalg.norm(queries, axis=1) == 0):
        raise ValueError("zero vectors cannot be searched")
    scores = (queries / np.linalg.norm(queries, axis=1, keepdims=True)) @ (corpus / np.linalg.norm(corpus, axis=1, keepdims=True)).T
    return [[document_ids[i] for i in np.argsort(-row, kind="stable")[:k]] for row in scores]


def sentence_windows(sentences, window_size=2):
    """Keep SciFact's original sentence indices for evidence attribution."""
    if window_size not in (1, 2):
        raise ValueError("window_size must be one or two")
    if window_size == 1 or len(sentences) < 2:
        return [{"text": sentence, "sentences": [i]} for i, sentence in enumerate(sentences) if sentence.strip()]
    return [
        {"text": " ".join(sentences[i:i + 2]).strip(), "sentences": [i, i + 1]}
        for i in range(len(sentences) - 1)
        if any(sentence.strip() for sentence in sentences[i:i + 2])
    ]


def aggregate_window_scores(windows):
    """Retain the highest probability and sentence location for each stance."""
    strongest = {}
    for window in windows:
        for label in ("support", "oppose", "neutral"):
            score = float(window["probabilities"][label])
            if label not in strongest or score > strongest[label]["probability"]:
                strongest[label] = {"probability": score, "sentences": list(window["sentences"])}
    return strongest


def gate_metrics(rows, threshold):
    """Evaluate only explicitly judged candidates; report unjudged separately."""
    counts = {"true_positive": 0, "false_positive": 0, "false_negative": 0,
              "true_negative": 0, "unjudged": 0}
    for row in rows:
        relevant = row.get("relevant")
        if relevant is None:
            counts["unjudged"] += 1
            continue
        if not isinstance(relevant, bool):
            raise TypeError("relevance judgments must be true, false, or null")
        score = float(row["score"])
        if not np.isfinite(score):
            raise ValueError("relevance scores must be finite")
        accepted = score >= threshold
        key = ("true_" if accepted == relevant else "false_") + ("positive" if accepted else "negative")
        counts[key] += 1
    tp, fp, fn = counts["true_positive"], counts["false_positive"], counts["false_negative"]
    return {**counts, "precision": tp / (tp + fp) if tp + fp else None,
            "recall": tp / (tp + fn) if tp + fn else None}


def tune_gate(rows):
    """Choose a threshold by judged-candidate F1 on the tuning split only."""
    if any(row.get("split") != "tuning" for row in rows):
        raise ValueError("gate tuning accepts tuning rows only")
    judged = [row for row in rows if row.get("relevant") is not None]
    labels = {row["relevant"] for row in judged}
    if labels != {True, False}:
        raise ValueError("gate tuning requires explicitly judged positives and negatives")
    scores = sorted({float(row["score"]) for row in judged})
    best = None
    for threshold in scores:
        metrics = gate_metrics(rows, threshold)
        precision, recall = metrics["precision"] or 0, metrics["recall"] or 0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0
        candidate = (f1, recall, threshold, metrics)
        if best is None or candidate[:3] > best[:3]:
            best = candidate
    return {"threshold": best[2], "f1": best[0], "metrics": best[3]}


def fit_calibrator(rows):
    """Fit correctness calibration only on the reserved calibration split."""
    if any(row.get("split") != "calibration" for row in rows):
        raise ValueError("calibration accepts calibration rows only")
    if not rows or any(not isinstance(row.get("correct"), bool) for row in rows):
        raise ValueError("calibration requires boolean correctness labels")
    if len({row["correct"] for row in rows}) != 2:
        raise ValueError("calibration requires correct and incorrect predictions")
    scores = np.asarray([[row["score"]] for row in rows], dtype=float)
    if not np.isfinite(scores).all():
        raise ValueError("calibration scores must be finite")
    model = LogisticRegression(random_state=0)
    return model.fit(scores, [row["correct"] for row in rows])
