"""Compare full-abstract scores with existing window scores on tuning claims."""
import json

from app.services.scifact_eval import sha256_file
from app.services.scifact_protocol import evidence_vote
from scripts.paper_protocol_analysis import ROOT, paired_reports
from scripts.scifact_records import stream_jsonl


def abstract_records(existing, rows, expected_pairs):
    scores = {}
    for row in rows:
        key = (str(row["claim_id"]), str(row["doc_id"]))
        if key in scores or len(row["windows"]) != 1:
            raise ValueError("Expected one score per distinct claim-paper pair")
        scores[key] = row["windows"][0]["probabilities"]
    if set(scores) != expected_pairs:
        raise ValueError("Abstract scores do not cover the retrieved candidates")
    result = []
    for record in existing:
        doc_ids = sorted({str(window["doc_id"]) for window in record["windows"]})
        windows = [{"doc_id": doc, "probabilities": scores[(str(record["claim_id"]), doc)]}
                   for doc in doc_ids]
        result.append({**record, "windows": windows})
    return result


def main():
    cache = ROOT / "cache"
    existing = json.loads((cache / "records_tuning_scifact.json").read_text(encoding="utf-8"))
    if existing["split"] != "tuning" or existing["model"] != "scifact":
        raise ValueError("Expected fine-tuned tuning records")
    retrieval_path = cache / "retrieval_tuning.json"
    retrieval = json.loads(retrieval_path.read_text(encoding="utf-8"))
    metadata = json.loads((cache / "abstract_nli_tuning_scifact.metadata.json").read_text(encoding="utf-8"))
    model = ROOT / "models" / "scifact_nli" / "model.safetensors"
    if (retrieval["split"] != "tuning" or metadata["split"] != "tuning"
            or metadata["retrieval_sha256"] != sha256_file(retrieval_path)
            or existing["retrieval_sha256"] != sha256_file(retrieval_path)
            or metadata["split_sha256"] != sha256_file(ROOT / "splits.json")
            or metadata["weights_sha256"] != sha256_file(model)):
        raise ValueError("Scoring provenance mismatch")
    expected = {(str(claim), str(doc)) for claim, docs in retrieval["results"].items() for doc in docs}
    if len(expected) != metadata["pair_count"]:
        raise ValueError("Unexpected retrieval pair count")
    abstract = abstract_records(existing["records"], stream_jsonl(cache / "abstract_nli_tuning_scifact.jsonl"), expected)
    thresholds = json.loads((cache / "vote_tuning.json").read_text(encoding="utf-8"))
    threshold = thresholds["models"]["scifact"]["stance_threshold"]
    gold = [row["gold"] for row in abstract]
    report = {"split": "tuning", "comparison": "window vs truncated full abstract, same fine-tuned model",
              "threshold": threshold, "warning": "Exploratory; threshold was selected on tuning data.", "policies": {}}
    for minimum in (1, 3):
        old = [evidence_vote(row["windows"], threshold, 1, min_relevant_chunks=minimum)
               for row in existing["records"]]
        new = [evidence_vote(row["windows"], threshold, 1, min_relevant_chunks=minimum) for row in abstract]
        report["policies"][str(minimum)] = paired_reports(gold, old, new)
    output = ROOT / "abstract_tuning_report.json"
    with output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
