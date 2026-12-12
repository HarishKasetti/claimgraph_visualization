import pytest

from scripts.multivers_export_scores import normalize_prediction, validate_predictions


def test_normalize_multivers_label_order():
    result = normalize_prediction({"claim_id": 1, "abstract_id": 2, "label_probs": [0.2, 0.3, 0.5]})
    assert result["probabilities"] == {"oppose": 0.2, "neutral": 0.3, "support": 0.5}
    with pytest.raises(ValueError, match="sum"):
        normalize_prediction({"claim_id": 1, "abstract_id": 2, "label_probs": [0.1, 0.1, 0.1]})


def test_predictions_require_exact_coverage():
    row = {"claim_id": 1, "abstract_id": 2, "label_probs": [0.2, 0.3, 0.5]}
    assert len(validate_predictions([row], {("1", "2")})) == 1
    with pytest.raises(ValueError, match="exactly"):
        validate_predictions([row], {("1", "2"), ("1", "3")})
    with pytest.raises(ValueError, match="Duplicate"):
        validate_predictions([row, row], {("1", "2")})
