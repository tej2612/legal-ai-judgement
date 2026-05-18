"""
Populate the Qdrant vector database for both approaches.

Usage:
    # Index US laws (Approach 1)
    python scripts/build_vectordb.py --approach us --data data/us_laws/us_laws.json

    # Index Indian Penal Code (Approach 2)
    python scripts/build_vectordb.py --approach indian --data data/indian_laws/Indian_Penal_Code.pdf
"""
from __future__ import annotations

import argparse
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(
        description="Build Qdrant vector DB for Legal AI."
    )
    parser.add_argument(
        "--approach",
        choices=["us", "indian"],
        required=True,
        help="Which approach to build the vector DB for.",
    )
    parser.add_argument(
        "--data",
        required=True,
        help="Path to the data file (JSON for US, PDF for Indian).",
    )
    args = parser.parse_args()

    if args.approach == "us":
        from src.rag.us_rag import build_index
        n = build_index(args.data)
        logger.info("US laws: %d documents indexed.", n)
    else:
        from src.rag.indian_rag import build_index
        n = build_index(args.data)
        logger.info("Indian Penal Code: %d chunks indexed.", n)


if __name__ == "__main__":
    main()
