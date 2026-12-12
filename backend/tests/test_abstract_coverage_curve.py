from scripts.abstract_coverage_curve import curve_point


def test_curve_reports_single_source_corroboration_and_mixed():
    def paper(doc, support, oppose):
        return {"doc_id": doc, "probabilities": {"support": support, "oppose": oppose}}
    rows = [{"gold": "SUPPORT", "windows": [paper("a", 0.9, 0.0)]},
            {"gold": "SUPPORT", "windows": [paper("a", 0.9, 0.0), paper("b", 0.9, 0.0)]},
            {"gold": "CONTRADICT", "windows": [paper("a", 0.9, 0.0), paper("b", 0.0, 0.9)]}]
    result = curve_point(rows, 0.8, 1, samples=50)
    assert result["coverage"]["estimate"] == 2 / 3
    assert result["single_source_rate"]["estimate"] == 1 / 3
    assert result["corroborated_rate"]["estimate"] == 1 / 3
    assert result["mixed_rate"]["estimate"] == 1 / 3
