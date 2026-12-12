import numpy as np
import pytest

from app.services.scifact_eval import (
    aggregate_window_scores,
    calibration_error,
    claim_label,
    classification_metrics,
    exact_retrieve,
    fit_calibrator,
    gate_metrics,
    make_splits,
    retrieval_metrics,
    sentence_windows,
    tune_gate,
)
from scripts.scifact_eval import index_corpus
from scripts.scifact_gate import candidates_for_claim
from scripts.scifact_gate_audit import deduplicate_rows
from scripts.scifact_gate_sample import sample_unjudged
from scripts.scifact_nli import candidate_pairs, portable_metadata, score_pair
from scripts.scifact_train import training_examples
from scripts.scifact_tune_gate import tune_judged_candidates


def test_portable_model_identity_requires_finetuned_weights():
    old = {"model": r"C:\project\eval\models\scifact_nli", "weights_sha256": "abc"}
    assert portable_metadata(old)["model"] == "scifact_nli"
    assert portable_metadata({**old, "weights_sha256": None})["model"] == old["model"]
    assert portable_metadata({**old, "model": "/other/model"})["model"] == "/other/model"


def test_splits_are_disjoint_and_reproducible():
    claims = [{"id": i, "claim": f"claim {i}", "evidence": {}} for i in range(40)]
    claims.append({"id": 40, "claim": "claim 1", "evidence": {}})
    splits = make_splits(claims)
    assert splits == make_splits(claims)
    sets = [set(ids) for ids in splits.values()]
    assert len(set.union(*sets)) == len(claims)
    assert all(not a & b for i, a in enumerate(sets) for b in sets[i + 1:])
    assert any({1, 40} <= group for group in sets)


def test_retrieval_and_gold_denominators():
    result = exact_retrieve([[1, 0]], [[0, 1], [1, 0], [0.9, 0.1]], [1, 2, 3], 2)
    assert result == [[2, 3]]
    claims = [{"id": 1, "evidence": {"2": [], "4": []}}, {"id": 2, "evidence": {}}]
    metrics = retrieval_metrics(claims, {1: result[0]}, 2)
    assert metrics["eligible_claims"] == 1
    assert metrics["hit_rate"] == 1
    assert metrics["recall"] == 0.5


def test_metrics_include_mixed_and_abstentions():
    mixed = {"evidence": {"1": [{"label": "SUPPORT"}, {"label": "CONTRADICT"}]}}
    assert claim_label(mixed) == "MIXED"
    result = classification_metrics(["SUPPORT", "MIXED"], ["SUPPORT", "NOT_ENOUGH_INFO"])
    assert "MIXED" in result["labels"]
    assert result["count"] == 2
    assert result["abstention_rate"] == 0.5
    assert np.isclose(calibration_error([0.1, 0.9], [0, 1]), 0.1)
    with pytest.raises(ValueError):
        calibration_error([1.1], [1])


def test_sentence_windows_and_strongest_stance_locations():
    windows = sentence_windows(["First.", "Second.", "Third."])
    assert windows == [
        {"text": "First. Second.", "sentences": [0, 1]},
        {"text": "Second. Third.", "sentences": [1, 2]},
    ]
    windows[0]["probabilities"] = {"support": 0.8, "oppose": 0.1, "neutral": 0.1}
    windows[1]["probabilities"] = {"support": 0.1, "oppose": 0.7, "neutral": 0.2}
    strongest = aggregate_window_scores(windows)
    assert strongest["support"] == {"probability": 0.8, "sentences": [0, 1]}
    assert strongest["oppose"] == {"probability": 0.7, "sentences": [1, 2]}
    with pytest.raises(ValueError):
        sentence_windows(["A."], 3)


def test_index_embeds_every_corpus_document():
    class FakeEmbedder:
        def embed(self, texts):
            return [[len(text), 1] for text in texts]

    documents = [{"doc_id": i, "title": f"Title {i}", "abstract": ["abstract"]} for i in range(5)]
    ids, vectors = index_corpus(documents, FakeEmbedder(), batch_size=2)
    assert ids == ["0", "1", "2", "3", "4"]
    assert vectors.shape == (5, 2)
    with pytest.raises(ValueError):
        index_corpus(documents + [documents[0]], FakeEmbedder())


def test_gate_tuning_uses_only_explicit_judgments_and_never_dev():
    rows = [
        {"split": "tuning", "score": 0.9, "relevant": True},
        {"split": "tuning", "score": 0.2, "relevant": False},
        {"split": "tuning", "score": 0.95, "relevant": None},
    ]
    result = tune_gate(rows)
    assert result["threshold"] == 0.9
    assert result["metrics"]["unjudged"] == 1
    assert result["metrics"]["precision"] == result["metrics"]["recall"] == 1
    assert gate_metrics(rows, 0.95)["false_negative"] == 1
    with pytest.raises(ValueError, match="tuning rows only"):
        tune_gate(rows + [{"split": "dev", "score": 1, "relevant": True}])
    with pytest.raises(ValueError, match="positives and negatives"):
        tune_gate(rows[:1])


def test_index_resumes_checkpoint_and_rejects_stale_metadata(tmp_path):
    class FailingEmbedder:
        def __init__(self):
            self.calls = 0

        def embed(self, texts):
            self.calls += 1
            if self.calls == 2:
                raise RuntimeError("interrupted")
            return [[1, 2] for _ in texts]

    class Embedder:
        def __init__(self):
            self.count = 0

        def embed(self, texts):
            self.count += len(texts)
            return [[1, 2] for _ in texts]

    docs = [{"doc_id": i, "title": "T", "abstract": ["A"]} for i in range(5)]
    checkpoint = tmp_path / "index.npz"
    with pytest.raises(RuntimeError, match="interrupted"):
        index_corpus(docs, FailingEmbedder(), 2, checkpoint, {"model": "A"})
    embedder = Embedder()
    ids, _ = index_corpus(docs, embedder, 2, checkpoint, {"model": "A"})
    assert ids == ["0", "1", "2", "3", "4"]
    assert embedder.count == 3
    with pytest.raises(ValueError, match="does not match"):
        index_corpus(docs, embedder, 2, checkpoint, {"model": "B"})


def test_training_examples_use_only_selected_claims_and_gold_sentences():
    claims = [
        {"id": 1, "claim": "A", "evidence": {"5": [{"sentences": [1], "label": "SUPPORT"}]}},
        {"id": 2, "claim": "B", "evidence": {}, "cited_doc_ids": [5]},
        {"id": 3, "claim": "C", "evidence": {}, "cited_doc_ids": [5]},
    ]
    documents = {"5": {"abstract": ["First", "Evidence"]}}
    examples = training_examples(claims, documents, {1, 2})
    assert examples == [("Evidence", "A", "SUPPORT"), ("First Evidence", "B", "NOT_ENOUGH_INFO")]


def test_calibrator_fits_reserved_split_and_rejects_dev():
    rows = [{"split": "calibration", "score": value, "correct": correct}
            for value, correct in [(0.1, False), (0.2, False), (0.8, True), (0.9, True)]]
    model = fit_calibrator(rows)
    assert model.predict_proba([[0.9]])[0, 1] > model.predict_proba([[0.1]])[0, 1]
    with pytest.raises(ValueError, match="calibration rows only"):
        fit_calibrator(rows + [{"split": "dev", "score": 0.5, "correct": True}])


def test_gate_candidates_preserve_unjudged_documents():
    claim = {"id": 1, "claim": "A", "evidence": {"5": []}}
    docs = {"5": {"title": "Gold", "abstract": ["A"]},
            "6": {"title": "Unknown", "abstract": ["B"]}}
    rows = candidates_for_claim(claim, ["5", "6"], docs)
    assert [row["relevant"] for row in rows] == ["true", ""]
    with pytest.raises(ValueError, match="missing"):
        candidates_for_claim(claim, ["7"], docs)


def test_gate_audit_rejects_conflicts_and_missing_candidates():
    row = {"claim_id": "1", "doc_id": "2", "score": "0.5"}
    assert deduplicate_rows([row, dict(row)], [("1", "2")]) == [row]
    with pytest.raises(ValueError, match="Conflicting"):
        deduplicate_rows([row, {**row, "score": "0.6"}], [("1", "2")])
    with pytest.raises(ValueError, match="do not match"):
        deduplicate_rows([row], [("1", "3")])


def test_gate_judgment_sample_is_reproducible_and_unjudged():
    rows = [{"claim_id": str(i), "relevant": "" if i < 8 else "true"} for i in range(10)]
    sample = sample_unjudged(rows, 4)
    assert sample == sample_unjudged(rows, 4)
    assert len(sample) == 4 and all(not row["relevant"] for row in sample)
    with pytest.raises(ValueError):
        sample_unjudged(rows, 9)


def test_nli_scores_actual_retrieved_windows_and_preserves_locations():
    claims = [{"id": 1, "claim": "C", "evidence": {"99": []}}]
    docs = {"2": {"abstract": ["First.", "Second.", "Third."]}}
    pairs = candidate_pairs(claims, {"1": ["2"]}, docs)
    assert len(pairs) == 1 and pairs[0]["doc_id"] == "2"
    def fake_predictor(claim, texts):
        assert claim == "C" and texts == ["First. Second.", "Second. Third."]
        return [{"probabilities": {"support": 0.8}, "hidden_state": [1.0]} for _ in texts]
    result = score_pair(pairs[0], fake_predictor)
    assert result["windows"][1]["sentences"] == [1, 2]
    with pytest.raises(ValueError, match="wrong number"):
        score_pair(pairs[0], lambda claim, texts: [])


def test_sample_weighted_gate_tuning_requires_real_judgments():
    scored = [
        {"claim_id": "1", "doc_id": str(i), "claim": "claim", "title": str(i),
         "abstract": "abstract", "relevant": "true" if i == 0 else "", "score": str(1 - i / 10)}
        for i in range(4)
    ]
    sample = [{key: row[key] for key in ("claim_id", "doc_id", "claim", "title", "abstract", "relevant")}
              for row in scored[1:]]
    with pytest.raises(ValueError, match="confirmed negatives"):
        tune_judged_candidates(scored, sample)
    sample[0]["relevant"] = "false"
    sample[1]["relevant"] = "true"
    result = tune_judged_candidates(scored, sample)
    assert result["counts"]["sample_false"] == 1
    assert result["counts"]["sample_unknown"] == 1
    assert 0 <= result["weighted_f1"] <= 1
    with pytest.raises(ValueError, match="text differs"):
        tune_judged_candidates(scored, [{**sample[0], "claim": "changed"}, *sample[1:]])
