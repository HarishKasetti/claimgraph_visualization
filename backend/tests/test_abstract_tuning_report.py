import pytest

from scripts.abstract_tuning_report import abstract_records


def test_abstract_records_keep_only_gated_papers_and_require_complete_scores():
    existing = [{"claim_id": "1", "gold": "SUPPORT", "windows": [
        {"doc_id": "2"}, {"doc_id": "2"}]}]
    probabilities = {"support": 0.9, "oppose": 0.05, "neutral": 0.05}
    rows = [{"claim_id": "1", "doc_id": doc, "windows": [{"probabilities": probabilities}]}
            for doc in ("2", "3")]
    result = abstract_records(existing, rows, {("1", "2"), ("1", "3")})
    assert result[0]["windows"] == [{"doc_id": "2", "probabilities": probabilities}]
    with pytest.raises(ValueError, match="cover"):
        abstract_records(existing, rows[:1], {("1", "2"), ("1", "3")})
