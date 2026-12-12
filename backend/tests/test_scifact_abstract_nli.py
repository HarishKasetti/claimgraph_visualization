import pytest

from scripts.scifact_abstract_nli import abstract_pairs


def test_abstract_pairs_use_complete_abstract_for_each_retrieved_paper():
    claims = [{"id": 1, "claim": "A claim"}]
    docs = {"2": {"abstract": ["First sentence.", "Second sentence."]}}
    assert abstract_pairs(claims, {"1": [2]}, docs) == [{
        "claim_id": "1", "doc_id": "2", "claim": "A claim",
        "text": "First sentence. Second sentence.", "sentences": [0, 1],
    }]
    with pytest.raises(ValueError, match="Missing corpus"):
        abstract_pairs(claims, {"1": [3]}, docs)
