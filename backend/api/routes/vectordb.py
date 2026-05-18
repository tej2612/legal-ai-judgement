"""
Vector DB management endpoints — trigger indexing of law data into Qdrant.
"""
from __future__ import annotations

import logging
from typing import Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)
router = APIRouter()


class IndexRequest(BaseModel):
    approach: Literal["us", "indian"] = Field(
        ...,
        description="Which collection to (re-)build.",
    )
    data_path: str | None = Field(
        default=None,
        description=(
            "Override the default data path. "
            "Leave blank to use the path configured in .env / config."
        ),
    )


class IndexResponse(BaseModel):
    approach: str
    documents_indexed: int
    message: str


@router.post("/vectordb/index", response_model=IndexResponse)
async def index_documents(req: IndexRequest):
    """
    Index law documents into the Qdrant vector database.

    - **us**: loads `US_LAWS_JSON` (JSON) → `us_laws` collection.
    - **indian**: loads `INDIAN_IPC_PDF` (PDF) → `indian_laws` collection.

    Safe to call multiple times — Qdrant will append to existing collections.
    """
    try:
        if req.approach == "us":
            from src.rag.us_rag import build_index
            n = build_index(req.data_path)
            return IndexResponse(
                approach="us",
                documents_indexed=n,
                message=f"Indexed {n} US law documents into Qdrant.",
            )
        else:
            from src.rag.indian_rag import build_index
            n = build_index(req.data_path)
            return IndexResponse(
                approach="indian",
                documents_indexed=n,
                message=f"Indexed {n} IPC chunks into Qdrant.",
            )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except Exception as exc:
        logger.exception("Indexing failed")
        raise HTTPException(status_code=500, detail=f"Indexing error: {exc}")


@router.get("/vectordb/collections")
async def list_collections():
    """List all Qdrant collections and their point counts."""
    from src.rag.vector_store import get_qdrant_client
    client = get_qdrant_client()
    collections = client.get_collections().collections
    result = []
    for col in collections:
        info = client.get_collection(col.name)
        result.append({
            "name": col.name,
            "points_count": info.points_count,
            "status": info.status,
        })
    return {"collections": result}
