"""Prepare a reproducible, blinded sample of unjudged tuning candidates."""
import csv
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "eval" / "cache"


def sample_unjudged(rows, size, seed=42):
    eligible = [row for row in rows if not row["relevant"].strip()]
    if size < 1 or size > len(eligible):
        raise ValueError("Sample size must be positive and no greater than the unjudged population")
    return random.Random(seed).sample(eligible, size)


def main():
    source = ROOT / "gate_tuning_clean.csv"
    with source.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    sample = sample_unjudged(rows, min(120, sum(not row["relevant"].strip() for row in rows)))
    target = ROOT / "gate_tuning_to_judge.csv"
    with target.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["claim_id", "doc_id", "claim", "title", "abstract", "relevant"])
        writer.writeheader()
        for row in sample:
            writer.writerow({key: row[key] for key in writer.fieldnames})
    print(f"Wrote {len(sample)} randomly sampled unjudged pairs to {target}")
    print("For each pair, enter true or false only if the abstract's relevance is clear; otherwise leave it blank.")


if __name__ == "__main__":
    main()
