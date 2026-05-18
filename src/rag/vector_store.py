"""
Unified Qdrant vector store client used by both RAG pipelines.
"""
from __future__ import annotations

import logging

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import Qdrant
from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, VectorParams

from src.config import settings

logger = logging.getLogger(__name__)

_embedding_model: HuggingFaceEmbeddings | None = None
_qdrant_client: QdrantClient | None = None


def get_embedding_model() -> HuggingFaceEmbeddings:
    global _embedding_model
    if _embedding_model is None:
        logger.info("Loading embedding model: %s", settings.embeddings.model)
        _embedding_model = HuggingFaceEmbeddings(
            model_name=settings.embeddings.model,
            model_kwargs={"device": "cpu"},
        )
    return _embedding_model


def get_qdrant_client() -> QdrantClient:
    global _qdrant_client
    if _qdrant_client is None:
        logger.info(
            "Connecting to Qdrant at %s:%s",
            settings.qdrant.host,
            settings.qdrant.port,
        )
        _qdrant_client = QdrantClient(
            host=settings.qdrant.host,
            port=settings.qdrant.port,
        )
    return _qdrant_client


def ensure_collection(collection_name: str) -> None:
    """Create a Qdrant collection if it does not already exist."""
    client = get_qdrant_client()
    if not client.collection_exists(collection_name=collection_name):
        logger.info("Creating Qdrant collection: %s", collection_name)
        client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(
                size=settings.embeddings.dim,
                distance=Distance.COSINE,
            ),
        )
    else:
        logger.debug("Collection '%s' already exists.", collection_name)


def get_vectorstore(collection_name: str) -> Qdrant:
    ensure_collection(collection_name)
    return Qdrant(
        client=get_qdrant_client(),
        collection_name=collection_name,
        embeddings=get_embedding_model(),
    )


def get_retriever(collection_name: str, k: int | None = None):
    vs = get_vectorstore(collection_name)
    return vs.as_retriever(
        search_kwargs={"k": k if k is not None else settings.rag.top_k}
    )
