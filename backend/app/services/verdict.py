def decide(distances, confidence, relevant_count, settings, *, unverifiable=False, conditional=False, conflicting=False):
    if unverifiable:
        return "Unverifiable"
    if relevant_count < settings.min_relevant_chunks:
        return "Insufficient Evidence"
    values = {key: value["distance"] for key, value in distances.items() if value["distance"] is not None}
    if not values:
        return "Insufficient Evidence"
    nearest = min(values, key=values.get)
    support, oppose = values.get("support"), values.get("oppose")
    if conflicting or (support is not None and oppose is not None and abs(support - oppose) <= settings.ambiguity_margin):
        return "Mixed Evidence"
    if nearest == "neutral" or confidence < settings.verdict_confidence_threshold:
        return "Insufficient Evidence"
    if conditional:
        return "Partially Supported"
    return "Supported" if nearest == "support" else "Contradicted"


def aggregate_papers(evidence, threshold):
    """Count each paper once per stance, retaining its strongest passage."""
    papers = {}
    for item in evidence:
        source_id = item["chunk"]["source_id"]
        for label in ("support", "oppose"):
            probability = item["stance"]["probabilities"].get(label, 0)
            if probability < threshold:
                continue
            key = (source_id, label)
            if key not in papers or probability > papers[key]["stance"]["probabilities"].get(label, 0):
                papers[key] = item
    return papers


def enough_relevant_evidence(evidence, settings):
    """Count stored chunks once, regardless of how many sentence windows they contain."""
    chunks = {item["chunk"]["chunk_id"] for item in evidence}
    papers = {item["chunk"]["source_id"] for item in evidence}
    return len(chunks) >= settings.min_relevant_chunks and len(papers) >= settings.min_evidence_papers


def decide_from_papers(papers, settings, *, conditional=False):
    support = [item for (_, label), item in papers.items() if label == "support"]
    oppose = [item for (_, label), item in papers.items() if label == "oppose"]
    support_sources = {source for source, label in papers if label == "support"}
    oppose_sources = {source for source, label in papers if label == "oppose"}
    if support and oppose and len(support_sources | oppose_sources) >= 2:
        return "Mixed Evidence"
    if support and oppose:
        return "Insufficient Evidence"
    if len(support) >= settings.min_evidence_papers:
        return "Partially Supported" if conditional else "Supported"
    if len(oppose) >= settings.min_evidence_papers:
        return "Contradicted"
    return "Insufficient Evidence"
