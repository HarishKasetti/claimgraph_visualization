import json

import numpy as np
import pytest

from app.services.scifact_eval import sha256_file
from app.services.scifact_freeze import require_frozen_protocol
from app.services.scifact_protocol import (
    calibrate_claims,
    evidence_vote,
    geometry_vote,
    nli_pair_query,
    scifact_label,
    tune_evidence_vote,
)
from scripts.scifact_calibrate import calibration_rows
from scripts.scifact_records import make_records
from scripts.scifact_report import compare_records, gate_report
from scripts.scifact_vote_tune import choose_models


def window(paper, support, oppose):
    return {"doc_id": paper, "probabilities": {"support": support, "oppose": oppose}}


def test_evidence_vote_counts_papers_and_retains_conflicts():
    assert evidence_vote([window("a", 0.9, 0), window("a", 0.95, 0)], 0.8, 2) == "NOT_ENOUGH_INFO"
    assert evidence_vote([window("a", 0.9, 0), window("b", 0.9, 0)], 0.8, 2) == "SUPPORT"
    assert evidence_vote([window("a", 0.9, 0), window("b", 0.9, 0)], 0.8, 2,
                         min_relevant_chunks=3) == "NOT_ENOUGH_INFO"
    assert evidence_vote([window("a", 0.9, 0), window("b", 0, 0.9)], 0.8, 2) == "MIXED"
    assert scifact_label("MIXED") == "NOT_ENOUGH_INFO"


def test_tuning_and_calibration_are_split_isolated():
    tuning = [{"split": "tuning", "gold": label, "windows": rows} for label, rows in [
        ("SUPPORT", [window("a", 0.9, 0), window("b", 0.9, 0)]),
        ("CONTRADICT", [window("a", 0, 0.9), window("b", 0, 0.9)]),
        ("NOT_ENOUGH_INFO", []),
    ]]
    result = tune_evidence_vote(tuning, [0.8], [2])
    assert result["macro_f1"] == 1.0
    with pytest.raises(ValueError, match="tuning records only"):
        tune_evidence_vote([{**tuning[0], "split": "dev"}], [0.8], [2])
    calibration = [{"split": "calibration", "gold": "SUPPORT", "verdict": verdict, "score": score}
                   for verdict, score in [("SUPPORT", 0.9), ("CONTRADICT", 0.1)]]
    assert len(calibrate_claims(calibration).classes_) == 2
    with pytest.raises(ValueError, match="calibration claims only"):
        calibrate_claims([{**calibration[0], "split": "dev"}])


def test_plane_missing_class_and_pair_space_query():
    verdict, detail = geometry_vote([1, 0], {"oppose": [[1, 0]]}, min_points=5, max_components=2, margin=0)
    assert verdict == "CONTRADICT"
    assert detail["support"]["distance"] is None
    assert np.allclose(nli_pair_query([{"hidden_state": [1, 2]}, {"hidden_state": [3, 4]}]), [2, 3])
    with pytest.raises(ValueError, match="finite"):
        nli_pair_query([{"hidden_state": [float("nan"), 1]}])


def test_records_require_real_retrieval_and_gate_before_nli():
    claims = [{"id": 1, "evidence": {"99": [{"label": "SUPPORT"}]}}]
    retrieval = {"1": ["2", "3"]}
    scores = [{"claim_id": "1", "doc_id": "2", "score": "0.9"},
              {"claim_id": "1", "doc_id": "3", "score": "0.1"}]
    probs = {"support": 0.8, "oppose": 0.1, "neutral": 0.1}
    nli = [{"claim_id": "1", "doc_id": doc, "windows": [{"probabilities": probs,
            "hidden_state": [0.2, 0.3], "sentences": [1, 2]}]} for doc in ("2", "3")]
    result = make_records(claims, retrieval, scores, nli, 0.5)
    assert result[0]["gold"] == "SUPPORT"
    assert [row["doc_id"] for row in result[0]["windows"]] == ["2"]
    assert result[0]["score"] == 0.8
    assert result[0]["windows"][0]["hidden_state"] == [0.2, 0.3]
    assert result[0]["windows"][0]["sentences"] == [1, 2]
    with pytest.raises(ValueError, match="cover every"):
        make_records(claims, retrieval, scores, nli[:1], 0.5)


def test_model_choice_uses_only_identical_tuning_claims():
    records = [{"claim_id": "1", "split": "tuning", "gold": "SUPPORT",
                "windows": [window("a", 0.9, 0), window("b", 0.9, 0)]}]
    docs = {model: {"split": "tuning", "model": model, "records": records,
                    "gate_threshold": 0.1, "threshold_sha256": "abc"}
            for model in ("baseline", "scifact")}
    result = choose_models(docs, [0.8], [2], 1)
    assert result["winner"] == "baseline"
    docs["scifact"]["split"] = "dev"
    with pytest.raises(ValueError, match="Only tuning"):
        choose_models(docs, [0.8], [2], 1)


def test_calibration_rows_use_selected_vote_and_validate_gate():
    selected = {"winner": "baseline", "gate_threshold": 0.1, "threshold_sha256": "abc",
                "models": {"baseline": {"stance_threshold": 0.8, "min_papers": 2,
                                        "min_relevant_chunks": 1}}}
    doc = {"split": "calibration", "model": "baseline", "gate_threshold": 0.1,
           "threshold_sha256": "abc", "records": [{"claim_id": "1", "split": "calibration", "gold": "SUPPORT", "score": 0.9,
             "windows": [window("a", 0.9, 0), window("b", 0.9, 0)]}]}
    assert calibration_rows(doc, selected)[0]["verdict"] == "SUPPORT"
    with pytest.raises(ValueError, match="reserved split"):
        calibration_rows({**doc, "split": "dev"}, selected)
    with pytest.raises(ValueError, match="relevance gate"):
        calibration_rows({**doc, "gate_threshold": 0.2}, selected)


def test_dev_requires_frozen_protocol(tmp_path):
    with pytest.raises(ValueError, match="requires a fitted, matching frozen protocol"):
        require_frozen_protocol(tmp_path)


def test_frozen_protocol_detects_changed_judgments(tmp_path):
    for name in ("records_tuning_baseline.json", "records_tuning_scifact.json", "records_calibration_baseline.json",
                 "gate_tuning_clean.csv", "gate_tuning_to_judge.csv", "gate_tuning.metadata.json", "calibrator_baseline.joblib"):
        (tmp_path / name).write_text(name, encoding="utf-8")
    threshold = {"scored_sha256": sha256_file(tmp_path / "gate_tuning_clean.csv"),
                 "judgments_sha256": sha256_file(tmp_path / "gate_tuning_to_judge.csv"),
                 "source_metadata_sha256": sha256_file(tmp_path / "gate_tuning.metadata.json")}
    threshold_path = tmp_path / "gate_tuning_threshold.json"
    threshold_path.write_text(json.dumps(threshold), encoding="utf-8")
    selection = {"split": "tuning", "winner": "baseline", "threshold_sha256": sha256_file(threshold_path),
                 "records_sha256": {model: sha256_file(tmp_path / f"records_tuning_{model}.json")
                                    for model in ("baseline", "scifact")}}
    selection_path = tmp_path / "vote_tuning.json"
    selection_path.write_text(json.dumps(selection), encoding="utf-8")
    metadata = {"split": "calibration", "model": "baseline", "selection_sha256": sha256_file(selection_path),
                "records_sha256": sha256_file(tmp_path / "records_calibration_baseline.json"),
                "calibrator_sha256": sha256_file(tmp_path / "calibrator_baseline.joblib")}
    (tmp_path / "calibrator_baseline.json").write_text(json.dumps(metadata), encoding="utf-8")
    assert require_frozen_protocol(tmp_path)["winner"] == "baseline"
    (tmp_path / "gate_tuning_to_judge.csv").write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="gate-selection input changed"):
        require_frozen_protocol(tmp_path)


def test_report_counts_ungated_and_unretrieved_gold_without_guessing_negatives():
    claims = [{"id": 1, "evidence": {"a": [{"label": "SUPPORT"}], "b": [{"label": "SUPPORT"}]}}]
    rows = [{"claim_id": "1", "doc_id": "a", "score": "0.9"},
            {"claim_id": "1", "doc_id": "c", "score": "0.8"}]
    report = gate_report(claims, rows, 0.5)
    assert report["recall"] == 0.5
    assert report["precision"] is None
    assert report["accepted_unjudged"] == 1


def test_report_comparison_keeps_missing_planes_and_uses_same_feature_spaces():
    window = {"doc_id": "a", "probabilities": {"support": 0.9, "oppose": 0.05, "neutral": 0.05},
              "hidden_state": [1.0, 0.0]}
    records = [{"claim_id": "1", "gold": "SUPPORT", "score": 0.9, "windows": [window]}]
    claims = {"1": {"id": 1, "evidence": {"a": [{"label": "SUPPORT"}]}}}
    vote = {"stance_threshold": 0.8, "min_papers": 1, "min_relevant_chunks": 1}
    geometry = {"min_points": 5, "max_components": 2, "margin": 0}
    report, stance, *_ = compare_records(records, claims, {"1": [1, 0]}, {"a": [1, 0]}, vote, geometry)
    assert report["evidence_vote"]["count"] == 1
    assert report["specter_planes"]["count"] == 1
    assert report["nli_pair_planes"]["count"] == 1
    assert stance["neutral_gold_papers"] == 0 and stance["three_class_macro_f1"] is None


def test_report_distinguishes_mixed_from_abstention():
    windows = [{"doc_id": "a", "probabilities": {"support": 0.9, "oppose": 0.05, "neutral": 0.05}, "hidden_state": [1, 0]},
               {"doc_id": "b", "probabilities": {"support": 0.05, "oppose": 0.9, "neutral": 0.05}, "hidden_state": [0, 1]}]
    records = [{"claim_id": "1", "gold": "SUPPORT", "score": 0.9, "windows": windows}]
    settings = {"stance_threshold": 0.8, "min_papers": 2, "min_relevant_chunks": 1}
    report, *_ = compare_records(records, {"1": {"evidence": {}}}, {"1": [1, 1]},
                                 {"a": [1, 0], "b": [0, 1]}, settings,
                                 {"min_points": 5, "max_components": 2, "margin": 0})
    assert report["evidence_vote"]["abstention_rate"] == 0
    assert report["evidence_vote"]["mixed_evidence_rate"] == 1
