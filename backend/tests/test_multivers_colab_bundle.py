import json
from zipfile import ZipFile

import pytest

from scripts.multivers_colab_bundle import export


def test_bundle_contains_only_tuning_inputs_and_exporter(tmp_path):
    inputs = tmp_path / "eval" / "multivers_tuning_input"
    inputs.mkdir(parents=True)
    scripts = tmp_path / "backend" / "scripts"
    scripts.mkdir(parents=True)
    (scripts / "multivers_export_scores.py").write_text("pass", encoding="utf-8")
    for name in ("claims.jsonl", "corpus.jsonl"):
        (inputs / name).write_text("", encoding="utf-8")
    (inputs / "metadata.json").write_text(json.dumps({"split": "tuning"}), encoding="utf-8")
    output = tmp_path / "bundle.zip"
    assert export(tmp_path, output) == 4
    with ZipFile(output) as bundle:
        assert len(bundle.namelist()) == 4
        assert all("dev" not in name and ".env" not in name for name in bundle.namelist())
    (inputs / "metadata.json").write_text(json.dumps({"split": "dev"}), encoding="utf-8")
    with pytest.raises(ValueError, match="tuning"):
        export(tmp_path, tmp_path / "bad.zip")
