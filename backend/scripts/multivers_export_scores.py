"""Export upstream MultiVerS tuning predictions including paper probabilities.

Run with the upstream MultiVerS environment and its multivers directory on
PYTHONPATH. The upstream predictor requires a CUDA GPU.
"""
import argparse
import json
import math
from pathlib import Path


def normalize_prediction(row):
    scores = [float(value) for value in row["label_probs"]]
    if len(scores) != 3 or any(not math.isfinite(x) or not 0 <= x <= 1 for x in scores):
        raise ValueError("Invalid MultiVerS probability vector")
    if abs(sum(scores) - 1.0) > 0.001:
        raise ValueError("MultiVerS probabilities must sum to one")
    return {"claim_id": str(row["claim_id"]), "doc_id": str(row["abstract_id"]),
            "probabilities": {"oppose": scores[0], "neutral": scores[1], "support": scores[2]}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--input-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()
    metadata = json.loads((args.input_dir / "metadata.json").read_text(encoding="utf-8"))
    if metadata.get("split") != "tuning":
        raise ValueError("Only tuning inputs are authorized")
    from predict import get_predictions

    upstream = argparse.Namespace(checkpoint_path=str(args.checkpoint),
        input_file=str(args.input_dir / "claims.jsonl"), corpus_file=str(args.input_dir / "corpus.jsonl"),
        output_file=str(args.output), batch_size=1, device=args.device, num_workers=0,
        no_nei=False, force_rationale=False, debug=False)
    with (args.input_dir / "claims.jsonl").open(encoding="utf-8") as stream:
        claims = [json.loads(line) for line in stream if line.strip()]
    expected = {(str(claim["id"]), str(doc)) for claim in claims for doc in claim["doc_ids"]}
    rows = validate_predictions(get_predictions(upstream), expected)
    with args.output.open("x", encoding="utf-8") as stream:
        for result in rows:
            stream.write(json.dumps(result) + "\n")
    print(f"Exported {len(rows)} claim-paper probabilities")


def validate_predictions(predictions, expected):
    results, seen = [], set()
    for prediction in predictions:
        result = normalize_prediction(prediction)
        key = (result["claim_id"], result["doc_id"])
        if key in seen:
            raise ValueError("Duplicate claim-paper result")
        seen.add(key)
        results.append(result)
    if seen != expected:
        raise ValueError("MultiVerS results must cover exactly the requested claim-paper pairs")
    return results


if __name__ == "__main__":
    main()
