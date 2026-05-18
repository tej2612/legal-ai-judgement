"""
RAG pipeline for Approach 2 — Indian Supreme Court Case Prediction.

Knowledge base: Indian Penal Code (PDF) stored in a Qdrant collection.
Model: LLaMA-3 8B continuously pre-trained on Indian SC cases + LoRA fine-tuned.
"""
from __future__ import annotations

import logging

from langchain.prompts import PromptTemplate
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader

from src.config import settings
from src.models.llm_loader import generate_prediction, get_approach2_model
from src.rag.vector_store import get_retriever, get_vectorstore

logger = logging.getLogger(__name__)

COLLECTION = settings.qdrant.collections.indian_laws

INSTRUCTION = (
    "You are a judge of the Supreme Court of India. "
    "Based on the following facts, legal arguments, court observations, and relevant sections of the "
    "Indian Penal Code retrieved from the knowledge base, analyze the case thoroughly and predict a "
    "well-reasoned outcome. "
    "State the likely ruling with reference to applicable IPC sections. "
    "If you don't know the answer, reply 'I don't know'."
)

_PROMPT_TEMPLATE = PromptTemplate(
    input_variables=["case_details", "retrieved_laws"],
    template=(
        "CASE DETAILS:\n{case_details}\n\n"
        "RELEVANT IPC SECTIONS:\n{retrieved_laws}\n\n"
        "Based on the above, predict the case outcome."
    ),
)


def build_index() -> int:
    """
    Load the Indian Penal Code PDF from the path in config.yaml and index into Qdrant.
    Returns the number of document chunks indexed.
    """
    pdf_path = settings.data.indian_ipc_pdf
    if not pdf_path.exists():
        raise FileNotFoundError(
            f"Indian Penal Code PDF not found at '{pdf_path}'. "
            "Update data.indian_ipc_pdf in config.yaml."
        )

    logger.info("Loading Indian Penal Code from %s", pdf_path)
    loader = PyPDFLoader(str(pdf_path))
    pages = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.rag.chunk_size,
        chunk_overlap=settings.rag.chunk_overlap,
    )
    chunks = splitter.split_documents(pages)

    vs = get_vectorstore(COLLECTION)
    vs.add_documents(chunks)
    logger.info(
        "Indexed %d IPC chunks into Qdrant collection '%s'.", len(chunks), COLLECTION
    )
    return len(chunks)


def predict(case_text: str, top_k: int | None = None) -> dict:
    """
    Run the Approach 2 RAG + LLM pipeline on an Indian SC legal case.
    """
    retriever = get_retriever(COLLECTION, k=top_k)
    law_docs = retriever.invoke(case_text)
    retrieved_laws = "\n\n".join(doc.page_content for doc in law_docs)

    combined_input = _PROMPT_TEMPLATE.format(
        case_details=case_text,
        retrieved_laws=retrieved_laws,
    )

    model, tokenizer = get_approach2_model()
    prediction = generate_prediction(
        model=model,
        tokenizer=tokenizer,
        instruction=INSTRUCTION,
        input_text=combined_input,
    )

    return {
        "approach": "approach2_indian",
        "prediction": prediction,
        "retrieved_laws": [
            {"page": doc.metadata.get("page", ""), "content": doc.page_content}
            for doc in law_docs
        ],
    }
