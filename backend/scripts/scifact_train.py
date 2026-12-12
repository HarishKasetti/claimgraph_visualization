"""Fine-tune the configured NLI model on the reserved SciFact training claims."""
import json
import random
from pathlib import Path

from app.services.scifact_eval import read_jsonl, sha256_file

ROOT = Path(__file__).resolve().parents[2] / "eval"


def training_examples(claims, documents, selected_ids):
    """Build rationale examples and weakly supervised NEI cited abstracts.

    NEI examples are cited abstracts for claims without annotated evidence;
    they are weak labels because SciFact annotations need not be exhaustive.
    """
    examples = []
    for claim in claims:
        if claim["id"] not in selected_ids:
            continue
        for doc_id, groups in claim["evidence"].items():
            doc = documents.get(str(doc_id))
            if not doc:
                raise ValueError(f"Missing evidence document {doc_id}")
            for group in groups:
                try:
                    premise = " ".join(doc["abstract"][index] for index in group["sentences"])
                except IndexError as exc:
                    raise ValueError(f"Invalid sentence reference in document {doc_id}") from exc
                if premise.strip():
                    examples.append((premise, claim["claim"], group["label"]))
        if not claim["evidence"]:
            for doc_id in claim.get("cited_doc_ids", []):
                doc = documents.get(str(doc_id))
                if doc and doc["abstract"]:
                    examples.append((" ".join(doc["abstract"]), claim["claim"], "NOT_ENOUGH_INFO"))
    return examples


def main():
    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    from app.config import Settings

    settings = Settings()
    manifest = json.loads((ROOT / "splits.json").read_text(encoding="utf-8"))
    train_path = ROOT / "data" / "claims_train.jsonl"
    corpus_path = ROOT / "data" / "corpus.jsonl"
    if manifest["train_sha256"] != sha256_file(train_path) or manifest["corpus_sha256"] != sha256_file(corpus_path):
        raise ValueError("Input dataset differs from the recorded split")
    claims = read_jsonl(train_path)
    documents = {str(doc["doc_id"]): doc for doc in read_jsonl(corpus_path)}
    examples = training_examples(claims, documents, set(manifest["splits"]["train"]))
    if {example[2] for example in examples} != {"SUPPORT", "CONTRADICT", "NOT_ENOUGH_INFO"}:
        raise ValueError("Training split must contain examples of all three labels")
    random.seed(manifest["seed"])
    torch.manual_seed(manifest["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(settings.nli_model)
    model = AutoModelForSequenceClassification.from_pretrained(settings.nli_model).to(device)
    labels = {str(name).casefold(): int(index) for index, name in model.config.id2label.items()}
    mapping = {"SUPPORT": labels["entailment"], "CONTRADICT": labels["contradiction"],
               "NOT_ENOUGH_INFO": labels["neutral"]}
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
    loader = DataLoader(examples, batch_size=settings.scifact_train_batch_size, shuffle=True)
    model.train()
    for epoch in range(settings.scifact_train_epochs):
        loss_sum = 0.0
        for step, (premises, hypotheses, targets) in enumerate(loader, start=1):
            tokens = tokenizer(list(premises), list(hypotheses), padding=True, truncation=True,
                               max_length=settings.scifact_train_max_length, return_tensors="pt").to(device)
            target = torch.tensor([mapping[label] for label in targets], device=device)
            optimizer.zero_grad()
            loss = model(**tokens, labels=target).loss
            loss.backward()
            optimizer.step()
            loss_sum += loss.item()
            if step % 25 == 0:
                print(f"epoch {epoch + 1}: {step}/{len(loader)} batches", flush=True)
        print(f"epoch {epoch + 1}: mean_loss={loss_sum / len(loader):.4f}", flush=True)
    output = ROOT / "models" / "scifact_nli"
    output.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output)
    tokenizer.save_pretrained(output)
    (output / "training.json").write_text(json.dumps({"base_model": settings.nli_model,
        "split_sha256": sha256_file(ROOT / "splits.json"), "examples": len(examples),
        "weak_nei_labels": True, "epochs": settings.scifact_train_epochs,
        "batch_size": settings.scifact_train_batch_size, "max_length": settings.scifact_train_max_length,
        "seed": manifest["seed"]}, indent=2), encoding="utf-8")
    print(f"Saved fine-tuned model to {output}")


if __name__ == "__main__":
    main()
