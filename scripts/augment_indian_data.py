"""
Data augmentation script for Approach 2 — Indian SC cases.

Mirrors the notebook workflow:
  1. Read raw case .txt files
  2. Retrieve relevant IPC sections from Qdrant (using the running Qdrant collection)
  3. Append <Relevant Laws>…</Relevant Laws> to each case file
  4. Write augmented files to the output folder

Usage:
    python scripts/augment_indian_data.py \
        --input  data/indian_laws/raw/ \
        --output data/indian_laws/augmented/ \
        --moved  data/indian_laws/processed/
"""
from __future__ import annotations

import argparse
import logging
import shutil
from pathlib import Path

from tqdm import tqdm

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input",  required=True, help="Folder of raw .txt case files")
    parser.add_argument("--output", required=True, help="Output folder for augmented files")
    parser.add_argument("--moved",  default=None,  help="Move processed input files here")
    args = parser.parse_args()

    input_path  = Path(args.input)
    output_path = Path(args.output)
    output_path.mkdir(parents=True, exist_ok=True)
    if args.moved:
        Path(args.moved).mkdir(parents=True, exist_ok=True)

    # Import here to avoid circular deps and allow the script to be run standalone
    from src.rag.vector_store import get_retriever
    from src.config import settings

    retriever = get_retriever(settings.INDIAN_LAWS_COLLECTION, k=5)

    txt_files = list(input_path.glob("*.txt"))
    logger.info("Found %d case files to augment", len(txt_files))

    for file_path in tqdm(txt_files, desc="Augmenting"):
        try:
            summary = file_path.read_text(encoding="utf-8")
        except Exception as exc:
            logger.warning("Skipping %s: %s", file_path.name, exc)
            continue

        # Retrieve relevant laws
        law_docs = retriever.invoke(summary)
        laws_text = "\n\n".join(doc.page_content for doc in law_docs)

        combined = summary + f"\n\n<Relevant Laws>\n\n{laws_text}\n\n</Relevant Laws>\n\n"

        out_name = file_path.stem + "+laws.txt"
        (output_path / out_name).write_text(combined, encoding="utf-8")

        if args.moved:
            shutil.move(str(file_path), str(Path(args.moved) / file_path.name))

    logger.info("Augmentation complete. Output in %s", output_path)


if __name__ == "__main__":
    main()
