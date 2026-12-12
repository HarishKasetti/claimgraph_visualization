import pytest

from scripts.multivers_prepare_tuning import prepare


def test_prepare_uses_only_gated_candidates_and_does_not_include_gold():
    claims = [{"id": 1, "claim": "Claim", "evidence": {"9": [{"label": "SUPPORT"}]}}]
    corpus = [{"doc_id": 2, "abstract": ["Text"], "title": "Paper"},
              {"doc_id": 9, "abstract": ["Gold"], "title": "Other"}]
    records = [{"claim_id": "1", "windows": [{"doc_id": "2"}, {"doc_id": "2"}]}]
    result, docs = prepare(claims, corpus, records)
    assert result == [{"id": 1, "claim": "Claim", "doc_ids": [2]}]
    assert [doc["doc_id"] for doc in docs] == [2]
    with pytest.raises(ValueError, match="Missing gated"):
        prepare(claims, [], records)
