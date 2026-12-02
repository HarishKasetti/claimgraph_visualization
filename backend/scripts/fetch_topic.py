import argparse
import asyncio
import logging

from app.services.fetch import fetch_papers


def main():
    parser = argparse.ArgumentParser(description="Search research papers")
    parser.add_argument("query")
    parser.add_argument("--max", type=int, default=10, dest="maximum")
    args = parser.parse_args()
    if args.maximum < 1:
        parser.error("--max must be positive")
    logging.basicConfig(level=logging.WARNING)
    papers = asyncio.run(fetch_papers(args.query, args.maximum))
    print(f"{'SOURCE':18} {'STATUS':10} {'DOI':32} TITLE")
    for paper in papers:
        print(f"{paper['source_type']:18} {paper['pub_status']:10} {(paper['doi'] or '-'):32} {paper['title']}")


if __name__ == "__main__":
    main()
