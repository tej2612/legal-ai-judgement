"""Health check endpoints."""
from fastapi import APIRouter
from qdrant_client.http.exceptions import UnexpectedResponse
from src.rag.vector_store import get_qdrant_client
from src.config import settings

router = APIRouter()


@router.get("/health")
async def health():
    """Basic liveness check."""
    return {"status": "ok", "service": "legal-ai-judgement"}


@router.get("/health/qdrant")
async def qdrant_health():
    """Check Qdrant connectivity and collection status."""
    client = get_qdrant_client()
    try:
        collections = [c.name for c in client.get_collections().collections]
        return {
            "status": "ok",
            "qdrant": f"{settings.QDRANT_HOST}:{settings.QDRANT_PORT}",
            "collections": collections,
        }
    except Exception as exc:
        return {"status": "error", "detail": str(exc)}
