"""Prepare and evaluate SciFact with an isolated full-corpus index."""
import argparse
import json
from pathlib import Path

import numpy as np

from app.services.scifact_eval import (
    claim_label,
    exact_retrieve,
    make_splits,
    read_jsonl,
    retrieval_metrics,
    sha256_file,
)

ROOT = Path(__file__).resolve().parents[2] / "eval"


def index_corpus(documents, embedder, batch_size=32, checkpoint=None, metadata=None):
    """Embed every corpus abstract, maintaining document ordering."""
    ids, vectors = [], []
    expected = [str(item["doc_id"]) for item in documents]
    if not expected or len(set(expected)) != len(expected):
        raise ValueError("Corpus must contain unique documents")
    if checkpoint is not None and checkpoint.exists():
        with np.load(checkpoint, allow_pickle=False) as archive:
            if json.loads(str(archive["metadata"])) != metadata:
                raise ValueError("Checkpoint does not match corpus and model settings")
            ids = archive["ids"].tolist()
            vectors = list(archive["vectors"])
        if ids != expected[:len(ids)] or len(ids) != len(vectors):
            raise ValueError("Checkpoint document order or vector count is invalid")
        print(f"Resuming from {len(ids)}/{len(documents)} papers", flush=True)
    for offset in range(len(ids), len(documents), batch_size):
        batch = documents[offset:offset + batch_size]
        texts = [f"{item['title']} [SEP] {' '.join(item['abstract'])}" for item in batch]
        embedded = np.asarray(embedder.embed(texts), dtype=np.float32)
        if embedded.ndim != 2 or len(embedded) != len(batch) or not np.isfinite(embedded).all():
            raise ValueError("Embedder returned invalid corpus vectors")
        ids.extend(str(item["doc_id"]) for item in batch)
        vectors.extend(embedded)
        if checkpoint is not None:
            temporary = checkpoint.with_name(checkpoint.name + ".tmp")
            with temporary.open("wb") as output:
                np.savez_compressed(output, ids=np.asarray(ids), vectors=np.asarray(vectors, dtype=np.float32),
                                    metadata=json.dumps(metadata))
            temporary.replace(checkpoint)
        print(f"Indexed {len(ids)}/{len(documents)} papers", flush=True)
    return ids, np.asarray(vectors, dtype=np.float32)


def index():
    from app.config import Settings
    from app.services.embed import SpecterEmbedder

    settings = Settings()
    corpus_path = ROOT / "data" / "corpus.jsonl"
    documents = read_jsonl(corpus_path)
    target = ROOT / "cache"
    target.mkdir(exist_ok=True)
    metadata = {"corpus_sha256": sha256_file(corpus_path), "model": settings.embedding_model,
                "adapter": settings.embedding_adapter, "count": len(documents)}
    checkpoint = target / "corpus.partial.npz"
    ids, _ = index_corpus(documents, SpecterEmbedder(settings), checkpoint=checkpoint, metadata=metadata)
    checkpoint.replace(target / "corpus.npz")
    print(f"Saved {len(ids)} vectors to {target / 'corpus.npz'}")


def retrieve_split(split, k):
    from app.config import Settings
    from app.services.embed import SpecterEmbedder

    settings = Settings()
    with np.load(ROOT / "cache" / "corpus.npz", allow_pickle=False) as archive:
        metadata = json.loads(str(archive["metadata"]))
        if (metadata["corpus_sha256"] != sha256_file(ROOT / "data" / "corpus.jsonl")
                or metadata["model"] != settings.embedding_model
                or metadata["adapter"] != settings.embedding_adapter):
            raise ValueError("Corpus or embedding configuration changed; rebuild the index")
        ids, vectors = archive["ids"].tolist(), archive["vectors"]
        corpus_ids = [str(doc["doc_id"]) for doc in read_jsonl(ROOT / "data" / "corpus.jsonl")]
        if ids != corpus_ids or metadata.get("count") != len(corpus_ids) or len(vectors) != len(corpus_ids):
            raise ValueError("Corpus index is incomplete or inconsistent; rebuild the index")
    if split == "dev":
        from app.services.scifact_freeze import require_frozen_protocol

        require_frozen_protocol(ROOT / "cache")
        claims = read_jsonl(ROOT / "data" / "claims_dev.jsonl")
    else:
        manifest = json.loads((ROOT / "splits.json").read_text(encoding="utf-8"))
        if manifest["train_sha256"] != sha256_file(ROOT / "data" / "claims_train.jsonl"):
            raise ValueError("Training data changed; prepare the splits again")
        selected = set(manifest["splits"][split])
        claims = [claim for claim in read_jsonl(ROOT / "data" / "claims_train.jsonl") if claim["id"] in selected]
    embedder = SpecterEmbedder(settings)
    results = {}
    query_vectors = {}
    for offset in range(0, len(claims), 32):
        batch = claims[offset:offset + 32]
        embedded = embedder.embed([item["claim"] for item in batch])
        matches = exact_retrieve(embedded, vectors, ids, k)
        results.update({item["id"]: docs for item, docs in zip(batch, matches)})
        query_vectors.update({item["id"]: vector for item, vector in zip(batch, embedded)})
        print(f"Retrieved {len(results)}/{len(claims)} claims", flush=True)
    metrics = retrieval_metrics(claims, results, k)
    print(json.dumps(metrics, indent=2))
    claims_path = ROOT / "data" / ("claims_dev.jsonl" if split == "dev" else "claims_train.jsonl")
    output = {"split": split, "k": k, "corpus": metadata, "metrics": metrics, "results": results, "query_vectors": query_vectors,
              "claims_sha256": sha256_file(claims_path)}
    (ROOT / "cache" / f"retrieval_{split}.json").write_text(json.dumps(output), encoding="utf-8")


def prepare():
    train_path = ROOT / "data" / "claims_train.jsonl"
    corpus_path = ROOT / "data" / "corpus.jsonl"
    claims = read_jsonl(train_path)
    splits = make_splits(claims)
    manifest = {"seed": 42, "train_sha256": sha256_file(train_path),
                "corpus_sha256": sha256_file(corpus_path), "splits": splits}
    target = ROOT / "splits.json"
    target.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {target}")
    for name, identifiers in splits.items():
        print(f"{name}: {len(identifiers)} claims")
    print(f"mixed-label train claims: {sum(claim_label(item) == 'MIXED' for item in claims)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "index", "retrieve"])
    parser.add_argument("--split", choices=["train", "tuning", "calibration", "dev"], default="tuning")
    parser.add_argument("--k", type=int, default=40)
    args = parser.parse_args()
    if args.k < 1:
        parser.error("--k must be positive")
    if args.command == "prepare":
        prepare()
    elif args.command == "index":
        index()
    else:
        retrieve_split(args.split, args.k)


if __name__ == "__main__":
    main()
