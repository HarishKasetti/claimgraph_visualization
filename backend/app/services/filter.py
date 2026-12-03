import re
from difflib import SequenceMatcher


def normalize_doi(doi: str | None) -> str:
    return re.sub(r"^(https?://(dx\.)?doi\.org/|doi:\s*)", "", (doi or "").strip().lower()).rstrip(" .")


def normalize_title(title: str) -> str:
    return " ".join(re.findall(r"\w+", title.casefold()))


def deduplicate(papers: list[dict]) -> list[dict]:
    unique: list[dict] = []
    for paper in papers:
        doi = normalize_doi(paper.get("doi"))
        title = normalize_title(paper.get("title") or "")
        if not title:
            continue
        match = next((item for item in unique if doi and doi == normalize_doi(item.get("doi"))), None)
        if match is None:
            match = next((item for item in unique if SequenceMatcher(None, title, normalize_title(item["title"])).ratio() >= 0.94), None)
        if match is None:
            unique.append(paper.copy())
        else:
            if paper.get("pub_status") == "retracted":
                match["pub_status"] = "retracted"
            if not match.get("doi") and doi:
                match["doi"] = paper["doi"]
            match["full_text_available"] = match["full_text_available"] or paper["full_text_available"]
            for field in ("abstract", "pdf_url"):
                if not match.get(field) and paper.get(field):
                    match[field] = paper[field]
    return unique
