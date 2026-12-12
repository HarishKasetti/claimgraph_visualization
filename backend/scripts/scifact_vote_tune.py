"""Select evidence-vote settings on tuning claims for both NLI models."""
import json
from pathlib import Path

from app.services.scifact_eval import sha256_file
from app.services.scifact_protocol import tune_evidence_vote

ROOT = Path(__file__).resolve().parents[2] / "eval" / "cache"


def choose_models(documents, thresholds, paper_counts, min_chunks):
    """Use identical tuning claims for both models; never inspect dev."""
    if set(documents) != {"baseline", "scifact"}:
        raise ValueError("Both baseline and SciFact models are required")
    reference = None
    results = {}
    for model in ("baseline", "scifact"):
        doc = documents[model]
        if doc["split"] != "tuning" or doc["model"] != model:
            raise ValueError("Only tuning records with the expected model can be selected")
        signature = [(row["claim_id"], row["gold"]) for row in doc["records"]]
        if reference is None:
            reference = (signature, doc["gate_threshold"], doc["threshold_sha256"])
        elif reference != (signature, doc["gate_threshold"], doc["threshold_sha256"]):
            raise ValueError("Models must use identical claims, gold labels and gate")
        results[model] = tune_evidence_vote(doc["records"], thresholds, paper_counts,
                                            min_relevant_chunks=min_chunks)
    # On ties retain the baseline; no choice is made using the dev split.
    winner = "scifact" if results["scifact"]["macro_f1"] > results["baseline"]["macro_f1"] else "baseline"
    return {"winner": winner, "models": results, "split": "tuning",
            "gate_threshold": reference[1], "threshold_sha256": reference[2]}


def main():
    from app.config import Settings

    settings = Settings()
    paths = {model: ROOT / f"records_tuning_{model}.json" for model in ("baseline", "scifact")}
    docs = {model: json.loads(path.read_text(encoding="utf-8")) for model, path in paths.items()}
    grid = settings.scifact_vote_paper_grid
    if any(count < settings.min_evidence_papers for count in grid):
        raise ValueError("Vote grid may not weaken the configured minimum evidence paper count")
    result = choose_models(docs, settings.scifact_vote_threshold_grid, grid, settings.min_relevant_chunks)
    result["records_sha256"] = {model: sha256_file(path) for model, path in paths.items()}
    result["search_grid"] = {"thresholds": settings.scifact_vote_threshold_grid, "paper_counts": grid,
                             "min_relevant_chunks": settings.min_relevant_chunks}
    output = ROOT / "vote_tuning.json"
    with output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps(result, indent=2))
    print(f"Saved tuning selection to {output}")


if __name__ == "__main__":
    main()
