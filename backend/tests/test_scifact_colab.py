import json

import pytest

from scripts.scifact_colab_bundle import bundle_files
from scripts.scifact_colab_import import validate_rows
from scripts.scifact_colab_import_gate import validate_gate_rows


def test_bundle_uses_explicit_allowlist_and_requires_model(tmp_path):
    required = ["backend/app/__init__.py", "backend/app/config.py", "backend/app/services/__init__.py",
                "backend/app/services/scifact_eval.py", "backend/app/services/scifact_freeze.py",
                "backend/scripts/__init__.py", "backend/scripts/scifact_nli.py", "eval/data/claims_train.jsonl",
                "eval/data/corpus.jsonl", "eval/splits.json", "eval/cache/retrieval_tuning.json",
                "eval/cache/retrieval_calibration.json"]
    for name in required:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("test", encoding="utf-8")
    with pytest.raises(FileNotFoundError):
        bundle_files(tmp_path)
    model = tmp_path / "eval" / "models" / "scifact_nli"
    model.mkdir(parents=True)
    for name in ("training.json", "config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json"):
        (model / name).write_text("test", encoding="utf-8")
    (model / "sensitive.txt").write_text("private", encoding="utf-8")
    (tmp_path / ".env").write_text("private", encoding="utf-8")
    paths = bundle_files(tmp_path)
    assert not any(path.name in {".env", "sensitive.txt"} for path in paths)


def test_import_rejects_wrong_order_and_incomplete_rows():
    lines = [json.dumps({"claim_id": "1", "doc_id": "2"}), json.dumps({"claim_id": "1", "doc_id": "3"})]
    assert validate_rows(lines, [("1", "2"), ("1", "3")]) == 2
    with pytest.raises(ValueError, match="order"):
        validate_rows(lines[::-1], [("1", "2"), ("1", "3")])


def test_dev_gate_import_rejects_missing_or_changed_rows():
    rows = [{"claim_id": "1", "doc_id": "a", "score": "0.9", "relevant": "true"},
            {"claim_id": "1", "doc_id": "b", "score": "-1.2", "relevant": ""}]
    expected = [("1", "a", "true"), ("1", "b", "")]
    assert validate_gate_rows(rows, expected) == 2
    with pytest.raises(ValueError, match="incomplete"):
        validate_gate_rows(rows[:1], expected)
    with pytest.raises(ValueError, match="order and annotations"):
        validate_gate_rows([{**rows[0], "relevant": ""}, rows[1]], expected)
    with pytest.raises(ValueError, match="finite"):
        validate_gate_rows([{**rows[0], "score": "nan"}, rows[1]], expected)
