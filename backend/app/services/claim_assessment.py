import httpx


def assess_claim(claim, settings):
    prompt = (
        "Classify the following claim before evidence retrieval. "
        "Return only JSON with boolean keys verifiable and conditional. "
        "A factual claim is verifiable if observations or scientific evidence could test it, "
        "even when it is false, extraordinary, unsupported, or you do not know whether it is true. "
        "Never judge whether the claim is true or whether evidence exists. "
        "Set verifiable false only for subjective opinions, future predictions, or claims too vague to test. "
        "Set conditional true only if the claim explicitly limits its assertion to a condition. "
        f"Claim: {claim}"
    )
    response = httpx.post(
        f"{settings.llm_base_url.rstrip('/')}/api/generate",
        json={"model": settings.llm_model, "prompt": prompt, "stream": False, "format": "json"},
        timeout=settings.llm_timeout_seconds,
    )
    response.raise_for_status()
    import json

    result = json.loads(response.json()["response"])
    if not isinstance(result.get("verifiable"), bool) or not isinstance(result.get("conditional"), bool):
        raise TypeError("LLM returned an invalid claim assessment")
    return result
