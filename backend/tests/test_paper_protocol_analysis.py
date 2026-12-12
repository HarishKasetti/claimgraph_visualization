import pytest

from scripts.paper_protocol_analysis import paired_reports, statistics


def test_mixed_and_insufficient_are_separate_and_precision_undefined():
    result = statistics(["SUPPORT", "CONTRADICT", "NOT_ENOUGH_INFO"],
                        ["MIXED", "CONTRADICT", "NOT_ENOUGH_INFO"])
    assert result["mixed_rate"] == pytest.approx(1 / 3)
    assert result["insufficient_rate"] == pytest.approx(1 / 3)
    assert result["precision_support"] is None
    assert result["precision_contradict"] == 1
    assert result["confusion_SUPPORT_MIXED"] == 1


def test_bootstrap_is_paired_reproducible_and_rejects_mismatch():
    gold = ["SUPPORT", "CONTRADICT", "NOT_ENOUGH_INFO"] * 3
    baseline = ["NOT_ENOUGH_INFO"] * 9
    first = paired_reports(gold, baseline, gold, samples=30)
    assert first == paired_reports(gold, baseline, gold, samples=30)
    assert first["macro_f1"]["difference_ci"] is not None
    with pytest.raises(ValueError):
        paired_reports(gold, baseline, gold[:-1])
