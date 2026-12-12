import hashlib
import json
import re

import torch
from redis.exceptions import RedisError
from transformers import AutoModelForSequenceClassification, AutoTokenizer


class StanceClassifier:
    def __init__(self, settings, cache):
        self.cache = cache
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(settings.nli_model)
        self.model = AutoModelForSequenceClassification.from_pretrained(settings.nli_model).to(self.device).eval()
        self.batch_size = settings.embedding_batch_size
        self.model_name = settings.nli_model

    def classify(self, claim, items):
        labels = {"entailment": "support", "contradiction": "oppose", "neutral": "neutral"}
        digest = hashlib.sha256(claim.encode()).hexdigest()
        results = [None] * len(items)
        missing = []
        for index, item in enumerate(items):
            passage_digest = hashlib.sha256(item["chunk"]["text"].encode()).hexdigest()
            model_digest = hashlib.sha256(self.model_name.encode()).hexdigest()
            key = f"stance:v2:{model_digest}:{digest}:{item['chunk']['chunk_id']}:{passage_digest}"
            try:
                cached = self.cache.get(key)
            except RedisError:
                cached = None
            if cached:
                results[index] = json.loads(cached)
            else:
                missing.append((index, key, item))
        for offset in range(0, len(missing), self.batch_size):
            batch = missing[offset:offset + self.batch_size]
            inputs = self.tokenizer([item["chunk"]["text"] for _, _, item in batch], [claim] * len(batch), padding=True, truncation=True, max_length=512, return_tensors="pt").to(self.device)
            with torch.inference_mode():
                probabilities = torch.softmax(self.model(**inputs).logits, dim=-1).cpu().tolist()
            for (index, key, _), scores in zip(batch, probabilities):
                mapped = {labels[str(self.model.config.id2label[i]).lower()]: float(score) for i, score in enumerate(scores)}
                results[index] = {"label": max(mapped, key=mapped.get), "probabilities": mapped}
                try:
                    self.cache.set(key, json.dumps(results[index]), ex=86400)
                except RedisError:
                    pass
        return results


def evidence_windows(items):
    """Make overlapping two-sentence passages while preserving evidence identity."""
    windows = []
    for item in items:
        sentences = [part.strip() for part in re.split(r"(?<=[.!?])\s+", item["chunk"]["text"]) if part.strip()]
        for index in range(max(1, len(sentences) - 1)):
            text = " ".join(sentences[index:index + 2])
            if not text:
                continue
            chunk = {**item["chunk"], "text": text, "sentence_start": index,
                     "sentence_end": min(index + 1, len(sentences) - 1)}
            windows.append({**item, "chunk": chunk})
    return windows
