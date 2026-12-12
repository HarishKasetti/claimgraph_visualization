"""Score actual retrieved SciFact abstracts in sentence windows.

Development scoring is allowed only after the tuning choice and independent
calibration are frozen. This command does not choose a threshold.
"""
import argparse
import json
from pathlib import Path

from filelock import FileLock, Timeout

from app.services.scifact_eval import read_jsonl, sentence_windows, sha256_file

ROOT = Path(__file__).resolve().parents[2] / "eval"


def portable_metadata(metadata):
    """Normalize older absolute fine-tuned model paths without relaxing hash checks."""
    result = dict(metadata)
    model = str(result.get("model", "")).replace("\\", "/").rstrip("/")
    if result.get("weights_sha256") and model.endswith("/eval/models/scifact_nli"):
        result["model"] = "scifact_nli"
    return result


def candidate_pairs(claims, retrieved, docs):
    """Use only retrieved abstracts; retain original sentence indices."""
    pairs = []
    for claim in claims:
        key = str(claim["id"])
        if key not in retrieved:
            raise ValueError(f"Missing retrieval results for claim {key}")
        for doc_id in map(str, retrieved[key]):
            if doc_id not in docs:
                raise ValueError(f"Missing retrieved corpus document {doc_id}")
            pairs.append({"claim_id": key, "doc_id": doc_id, "claim": claim["claim"],
                          "windows": sentence_windows(docs[doc_id]["abstract"])})
    return pairs


def score_pair(pair, predictor):
    """Score every window, retaining separate support and oppose evidence."""
    windows = pair["windows"]
    predictions = predictor(pair["claim"], [window["text"] for window in windows])
    if len(predictions) != len(windows):
        raise ValueError("Predictor returned the wrong number of windows")
    return {"claim_id": pair["claim_id"], "doc_id": pair["doc_id"],
            "windows": [{**window, **prediction} for window, prediction in zip(windows, predictions)]}


class NLIPredictor:
    def __init__(self, model_name, max_length, batch_size):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.max_length = max_length
        self.batch_size = batch_size
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name).to(self.device).eval()
        label_map = {"entailment": "support", "contradiction": "oppose", "neutral": "neutral"}
        self.labels = {int(index): label_map[str(label).casefold()]
                       for index, label in self.model.config.id2label.items()}
        if set(self.labels.values()) != set(label_map.values()):
            raise ValueError("The NLI model must expose entailment, contradiction and neutral labels")

    def __call__(self, claim, texts):
        result = []
        for offset in range(0, len(texts), self.batch_size):
            batch = texts[offset:offset + self.batch_size]
            inputs = self.tokenizer(batch, [claim] * len(batch), padding=True, truncation=True,
                                    max_length=self.max_length, return_tensors="pt").to(self.device)
            with self.torch.inference_mode():
                output = self.model(**inputs, output_hidden_states=True)
                probabilities = self.torch.softmax(output.logits, dim=-1).cpu().tolist()
                features = output.hidden_states[-1][:, 0, :].cpu().tolist()
            for scores, vector in zip(probabilities, features):
                result.append({"probabilities": {self.labels[index]: float(score)
                                                 for index, score in enumerate(scores)},
                               "hidden_state": vector})
        return result


def run(split, model_kind):
    from app.config import Settings

    settings = Settings()
    manifest_path = ROOT / "splits.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    train_path = ROOT / "data" / "claims_train.jsonl"
    corpus_path = ROOT / "data" / "corpus.jsonl"
    if sha256_file(train_path) != manifest["train_sha256"] or sha256_file(corpus_path) != manifest["corpus_sha256"]:
        raise ValueError("Data differs from the recorded train/validation splits")
    retrieval_path = ROOT / "cache" / f"retrieval_{split}.json"
    retrieved = json.loads(retrieval_path.read_text(encoding="utf-8"))
    if retrieved["split"] != split or retrieved["corpus"]["corpus_sha256"] != manifest["corpus_sha256"]:
        raise ValueError("Retrieval provenance does not match the selected split")
    if split == "dev":
        from app.services.scifact_freeze import require_frozen_protocol

        require_frozen_protocol(ROOT / "cache")
        dev_path = ROOT / "data" / "claims_dev.jsonl"
        if retrieved.get("claims_sha256") != sha256_file(dev_path):
            raise ValueError("Dev claims differ from the saved retrieval")
        claims = read_jsonl(dev_path)
        selected = {claim["id"] for claim in claims}
    else:
        selected = set(manifest["splits"][split])
        claims = [claim for claim in read_jsonl(train_path) if claim["id"] in selected]
    if len(claims) != len(selected) or set(retrieved["results"]) != {str(claim["id"]) for claim in claims}:
        raise ValueError("Retrieval does not cover the complete selected split")
    docs = {str(doc["doc_id"]): doc for doc in read_jsonl(corpus_path)}
    pairs = candidate_pairs(claims, retrieved["results"], docs)
    model_dir = ROOT / "models" / "scifact_nli"
    model_name = settings.nli_model
    weights_hash = None
    if model_kind == "scifact":
        training_path = model_dir / "training.json"
        training = json.loads(training_path.read_text(encoding="utf-8"))
        if training["split_sha256"] != sha256_file(manifest_path) or training["base_model"] != settings.nli_model:
            raise ValueError("Fine-tuned model provenance does not match this split and base model")
        weights_hash = sha256_file(model_dir / "model.safetensors")
        model_name = str(model_dir)
    metadata = {"split": split, "split_sha256": sha256_file(manifest_path),
                "retrieval_sha256": sha256_file(retrieval_path), "model": "scifact_nli" if model_kind == "scifact" else model_name,
                "weights_sha256": weights_hash, "max_length": settings.scifact_train_max_length,
                "window_size": 2, "pair_count": len(pairs)}
    if split == "dev":
        tuning_meta = json.loads((ROOT / "cache" / f"nli_tuning_{model_kind}.metadata.json").read_text(encoding="utf-8"))
        tuning_meta = portable_metadata(tuning_meta)
        if any(metadata[key] != tuning_meta[key] for key in ("model", "weights_sha256", "max_length", "window_size")):
            raise ValueError("Dev NLI configuration differs from the tuned model")
    output = ROOT / "cache" / f"nli_{split}_{model_kind}.jsonl"
    meta_path = ROOT / "cache" / f"nli_{split}_{model_kind}.metadata.json"
    completed = 0
    if output.exists():
        if not meta_path.exists() or portable_metadata(json.loads(meta_path.read_text(encoding="utf-8"))) != metadata:
            raise ValueError("Existing NLI output has mismatched provenance")
        with output.open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                if completed >= len(pairs) or (row["claim_id"], row["doc_id"]) != (
                    pairs[completed]["claim_id"], pairs[completed]["doc_id"]
                ):
                    raise ValueError("Existing NLI output has inconsistent pair order")
                completed += 1
    else:
        meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    if completed == len(pairs):
        print(f"All {completed} pairs already scored")
        return
    predictor = NLIPredictor(model_name, settings.scifact_train_max_length, settings.scifact_train_batch_size)
    with output.open("a", encoding="utf-8") as stream:
        for index, pair in enumerate(pairs[completed:], start=completed + 1):
            result = score_pair(pair, predictor)
            stream.write(json.dumps(result, ensure_ascii=False) + "\n")
            stream.flush()
            print(f"Scored {index}/{len(pairs)} claim-paper pairs", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", required=True, choices=["tuning", "calibration", "dev"])
    parser.add_argument("--model", required=True, choices=["baseline", "scifact"])
    args = parser.parse_args()
    try:
        with FileLock(str(ROOT / "cache" / f"nli_{args.split}_{args.model}.lock"), timeout=0):
            run(args.split, args.model)
    except Timeout as exc:
        raise SystemExit("This NLI scoring process is already running") from exc


if __name__ == "__main__":
    main()
