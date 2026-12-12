from types import SimpleNamespace

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression

from app.services.calibrate import confidence
from app.services.geometry import distances
from app.services.retrieve import (
    filter_candidates,
    has_claim_coverage,
    validated_relevance_threshold,
)
from app.services.stance import evidence_windows
from app.services.verdict import aggregate_papers, decide, decide_from_papers

SETTINGS = SimpleNamespace(min_relevant_chunks=3, ambiguity_margin=0.25, verdict_confidence_threshold=0.65)


def test_evidence_windows_preserve_source_and_original_chunk():
    items = [{"chunk": {"chunk_id": "one", "source_id": "paper", "text": "One. Two. Three."}, "vector": [1, 2]}]
    windows = evidence_windows(items)
    assert [item["chunk"]["text"] for item in windows] == ["One. Two.", "Two. Three."]
    assert all(item["chunk"]["source_id"] == "paper" and item["chunk"]["chunk_id"] == "one" for item in windows)
    assert items[0]["chunk"]["text"] == "One. Two. Three."


def test_planes_and_missing_classes():
    support = np.array([[1, 0, i / 100] for i in range(5)])
    oppose = np.array([[0, 1, i / 100] for i in range(5)])
    result = distances([1, 0, 0.02], {"support": support, "oppose": oppose})
    assert result["support"]["distance"] < result["oppose"]["distance"]
    assert result["neutral"] == {"method": "no plane", "distance": None}
    assert decide(result, 0.9, 5, SETTINGS) == "Supported"
    result = distances([5, 0, 0], {"oppose": [[5, 0, 0]]})
    assert result["support"]["distance"] is None
    assert result["oppose"]["method"] == "centroid"
    assert decide(result, 0.9, 5, SETTINGS) == "Contradicted"


def test_verdict_edges(tmp_path):
    planes = {"support": {"distance": 1}, "oppose": {"distance": 1.1}, "neutral": {"distance": None}}
    assert decide(planes, 0.9, 5, SETTINGS) == "Mixed Evidence"
    assert decide(planes, 0.9, 0, SETTINGS) == "Insufficient Evidence"
    assert decide(planes, 0.9, 5, SETTINGS, unverifiable=True) == "Unverifiable"
    planes["oppose"]["distance"] = 5
    assert decide(planes, 0.9, 5, SETTINGS, conditional=True) == "Partially Supported"
    assert confidence(0, tmp_path / "missing.joblib") == (0.5, False)


def test_confidence_requires_matching_fitted_calibration(tmp_path):
    model = LogisticRegression().fit([[0.1], [0.2], [0.8], [0.9]], [False, False, True, True])
    path = tmp_path / "calibrator.joblib"
    joblib.dump(model, path)
    assert confidence(0, path, expected_context={"model": "m"}) == (0.5, False)
    joblib.dump({"model": model, "split": "calibration", "target": "verdict_correctness",
                 "context": {"model": "m"}}, path)
    assert confidence(0, path) == (0.5, False)
    assert confidence(0, path, expected_context={"model": "different"}) == (0.5, False)
    assert confidence(0, path, expected_context={"model": "m"})[1] is True


def test_verdict_requires_independent_papers():
    settings = SimpleNamespace(min_evidence_papers=2)
    def item(source, label, score):
        return {"chunk": {"source_id": source}, "stance": {"label": label, "probabilities": {label: score}}}
    evidence = [item("one", "support", 0.95), item("one", "support", 0.9)]
    assert decide_from_papers(aggregate_papers(evidence, 0.8), settings) == "Insufficient Evidence"
    evidence.append(item("two", "support", 0.9))
    assert decide_from_papers(aggregate_papers(evidence, 0.8), settings) == "Supported"
    evidence.append(item("three", "oppose", 0.9))
    assert decide_from_papers(aggregate_papers(evidence, 0.8), settings) == "Mixed Evidence"
    same_source = [item("one", "support", 0.95), item("one", "oppose", 0.95)]
    assert decide_from_papers(aggregate_papers(same_source, 0.8), settings) == "Insufficient Evidence"


def test_relevance_requires_the_specific_claim_subject():
    claim = "Intermittent fasting cures cancer"
    assert not has_claim_coverage(claim, "Intermittent fasting reduces body weight in adults", 0.8)
    assert has_claim_coverage(claim, "A cancer study evaluated intermittent fasting", 0.8)


def test_diagnostic_and_production_reject_irrelevant_papers():
    claim = "A high microerythrocyte count raises vulnerability to severe anemia in thalassemia subjects."
    relevant = {"chunk": {"text": "High microerythrocyte count and vulnerability to severe anemia in thalassemia subjects"}}
    unrelated = {"chunk": {"text": "Structural homeostasis of dendritic synaptic input"}}
    reranker = SimpleNamespace(predict=lambda pairs: [1.0, -1.0])
    settings = SimpleNamespace(relevance_threshold=0, min_claim_term_coverage=0.8)
    assert filter_candidates(claim, [relevant, unrelated], reranker, settings) == [relevant]


def test_gate_uses_scores_not_word_overlap():
    candidate = {"chunk": {"text": "The intervention decreased weight."}}
    settings = SimpleNamespace(relevance_threshold=0.0)
    reranker = SimpleNamespace(predict=lambda pairs: [1.0])
    assert filter_candidates("Fasting reduces body mass", [candidate], reranker, settings) == [candidate]


def test_gate_rejects_changed_review_or_wrong_reranker(tmp_path):
    import hashlib
    import json

    import pytest

    metadata = {"reranker_model": "model-a"}
    files = {"gate_tuning_clean.csv": b"scores", "gate_tuning_to_judge.csv": b"labels",
             "gate_tuning.metadata.json": json.dumps(metadata).encode()}
    for name, data in files.items():
        (tmp_path / name).write_bytes(data)
    artifact = {"threshold": -0.5, "counts": {"sample_false": 3},
                "scored_sha256": hashlib.sha256(files["gate_tuning_clean.csv"]).hexdigest(),
                "judgments_sha256": hashlib.sha256(files["gate_tuning_to_judge.csv"]).hexdigest(),
                "source_metadata_sha256": hashlib.sha256(files["gate_tuning.metadata.json"]).hexdigest()}
    path = tmp_path / "threshold.json"
    path.write_text(json.dumps(artifact), encoding="utf-8")
    settings = SimpleNamespace(relevance_threshold_path=path, reranker_model="model-a")
    assert validated_relevance_threshold(settings) == -0.5
    settings.reranker_model = "other"
    with pytest.raises(ValueError, match="different reranker"):
        validated_relevance_threshold(settings)
    settings.reranker_model = "model-a"
    (tmp_path / "gate_tuning_to_judge.csv").write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="inputs have changed"):
        validated_relevance_threshold(settings)


def test_geometry_is_invariant_to_vector_scale():
    groups = {"support": [[1, 2, 0], [1, 1, 0]], "neutral": [[0, 1, 2]]}
    a = distances([2, 3, 1], groups)
    b = distances([20, 30, 10], {key: (np.asarray(values) * 17).tolist() for key, values in groups.items()})
    for label in ("support", "neutral"):
        assert np.isclose(a[label]["distance"], b[label]["distance"])


def test_plane_has_at_most_two_dimensions():
    # A third independent direction must remain outside the fitted plane.
    vectors = np.array([[1, x, y, z] for x, y, z in [
        (-0.4, 0, 0), (0.4, 0, 0), (0, -0.3, 0), (0, 0.3, 0),
        (0, 0, -0.1), (0, 0, 0.1),
    ]])
    result = distances([1, 0, 0, 0.2], {"support": vectors}, max_components=8)
    assert result["support"]["method"] == "plane"
    assert result["support"]["distance"] > 0
