"""
RAG pipeline for Approach 1 — US Case Outcome Prediction.

Knowledge base: US Code (JSON) stored in a Qdrant collection.
Model: LLaMA-3 8B + LoRA adapter trained on 250 US case summaries.
"""
from __future__ import annotations

import json
import logging

from langchain.prompts import PromptTemplate
from langchain.schema import Document

from src.config import settings
from src.models.llm_loader import generate_prediction, get_approach1_model
from src.rag.vector_store import get_retriever, get_vectorstore

logger = logging.getLogger(__name__)

COLLECTION = settings.qdrant.collections.us_laws

INSTRUCTION = (
    "You are a legal judge specializing in US law. "
    "Based on the following case background, key findings, and relevant US laws retrieved "
    "from the knowledge base, predict a well-reasoned outcome for this case. "
    "State the likely ruling and explain which laws apply and why. "
    "If you cannot determine the outcome, reply 'Insufficient information to determine the outcome.'"
)

_PROMPT_TEMPLATE = PromptTemplate(
    input_variables=["case_details", "retrieved_laws"],
    template=(
        "CASE DETAILS:\n{case_details}\n\n"
        "RELEVANT US LAWS:\n{retrieved_laws}\n\n"
        "Based on the above, predict the case outcome."
    ),
)


def build_index() -> int:
    """
    Load US laws from the path in config.yaml and index into Qdrant.
    Returns the number of documents indexed.
    """
    json_path = settings.data.us_laws_json
    if not json_path.exists():
        raise FileNotFoundError(
            f"US laws JSON not found at '{json_path}'. "
            "Update data.us_laws_json in config.yaml."
        )

    logger.info("Loading US laws from %s", json_path)
    with open(json_path, encoding="utf-8") as f:
        records = json.load(f)

    documents = [
        Document(
            page_content=r.get("text", r.get("content", "")),
            metadata={"section": r.get("section", "")},
        )
        for r in records
        if r.get("text") or r.get("content")
    ]

    vs = get_vectorstore(COLLECTION)
    vs.add_documents(documents)
    logger.info(
        "Indexed %d US law documents into Qdrant collection '%s'.",
        len(documents),
        COLLECTION,
    )
    return len(documents)


def predict(case_text: str, top_k: int | None = None) -> dict:
    """
    Run the Approach 1 RAG + LLM pipeline on a US legal case.
    """
    retriever = get_retriever(COLLECTION, k=top_k)
    law_docs = retriever.invoke(case_text)
    retrieved_laws = "\n\n".join(doc.page_content for doc in law_docs)

    combined_input = _PROMPT_TEMPLATE.format(
        case_details=case_text,
        retrieved_laws=retrieved_laws,
    )

    model, tokenizer = get_approach1_model()
    prediction = generate_prediction(
        model=model,
        tokenizer=tokenizer,
        instruction=INSTRUCTION,
        input_text=combined_input,
    )

    return {
        "approach": "approach1_us",
        "prediction": prediction,
        "retrieved_laws": [
            {"section": doc.metadata.get("section", ""), "content": doc.page_content}
            for doc in law_docs
        ],
    }
