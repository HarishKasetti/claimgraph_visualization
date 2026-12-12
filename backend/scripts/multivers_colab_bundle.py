"""Package the prepared tuning inputs and probability exporter for Colab."""
import argparse
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[2]


def files_for_bundle(root):
    names = ("backend/scripts/multivers_export_scores.py", "eval/multivers_tuning_input/claims.jsonl",
             "eval/multivers_tuning_input/corpus.jsonl", "eval/multivers_tuning_input/metadata.json")
    paths = [root / name for name in names]
    if not all(path.is_file() for path in paths):
        raise FileNotFoundError("Prepare the MultiVerS tuning inputs before bundling")
    metadata = json.loads(paths[-1].read_text(encoding="utf-8"))
    if metadata.get("split") != "tuning":
        raise ValueError("Only tuning inputs may be exported")
    return paths


def export(root, destination):
    files = files_for_bundle(root)
    with ZipFile(destination, "x", compression=ZIP_DEFLATED) as bundle:
        for path in files:
            bundle.write(path, path.relative_to(root).as_posix())
    return len(files)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "eval" / "multivers_tuning_colab.zip")
    args = parser.parse_args()
    print(f"Bundled {export(ROOT, args.output)} files to {args.output}")


if __name__ == "__main__":
    main()
