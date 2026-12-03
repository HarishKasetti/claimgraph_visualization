import io
import logging
import xml.etree.ElementTree as ET

import httpx
import pdfplumber

logger = logging.getLogger(__name__)


def parse_tei(xml):
    root = ET.fromstring(xml)
    ns = {"t": "http://www.tei-c.org/ns/1.0"}
    sections = []
    for div in root.findall(".//t:text/t:body//t:div", ns):
        head = div.find("t:head", ns)
        name = " ".join(head.itertext()).strip() if head is not None else "Body"
        for paragraph in div.findall("./t:p", ns):
            text = " ".join(" ".join(paragraph.itertext()).split())
            if text:
                coords = paragraph.get("coords", "").split(",", 1)[0]
                sections.append({"text": text, "section": name, "page": int(coords) if coords.isdigit() else None, "parse_method": "grobid"})
    return sections


def parse_pdfplumber(pdf):
    with pdfplumber.open(io.BytesIO(pdf)) as document:
        return [{"text": text, "section": "Body", "page": number, "parse_method": "pdfplumber"}
                for number, page in enumerate(document.pages, 1) if (text := page.extract_text())]


async def parse_paper(paper, client, grobid_url):
    pdf = None
    if paper.get("pdf_url"):
        try:
            response = await client.get(paper["pdf_url"], follow_redirects=True)
            response.raise_for_status()
            pdf = response.content
            if not pdf.startswith(b"%PDF-"):
                raise ValueError("Downloaded content is not a PDF")
        except (httpx.HTTPError, ValueError):
            logger.warning("PDF unavailable for %s", paper.get("title"))
            pdf = None
    if pdf:
        try:
            response = await client.post(f"{grobid_url.rstrip('/')}/api/processFulltextDocument", files={"input": ("paper.pdf", pdf, "application/pdf")}, data={"teiCoordinates": "p"})
            response.raise_for_status()
            sections = parse_tei(response.content)
            if sections:
                return sections
        except (httpx.HTTPError, ET.ParseError, ValueError):
            logger.warning("GROBID unavailable or could not parse PDF")
        try:
            sections = parse_pdfplumber(pdf)
            if sections:
                return sections
        except Exception:  # noqa: BLE001 - malformed PDFs must not prevent abstract fallback
            logger.warning("pdfplumber could not parse PDF")
    abstract = paper.get("abstract") or ""
    return [{"text": abstract, "section": "Abstract", "page": None, "parse_method": "abstract"}] if abstract.strip() else []
