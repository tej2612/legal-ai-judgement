"""
FastAPI application entry point for Legal AI Judgement Prediction.
"""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.config import settings
from backend.api.routes import predict, health, vectordb

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup / shutdown hooks."""
    logger.info("Legal AI backend starting up…")
    # Pre-warm the embedding model at startup so the first request is fast.
    from src.rag.vector_store import get_embedding_model
    get_embedding_model()
    logger.info("Embedding model warmed up.")
    yield
    logger.info("Legal AI backend shutting down.")


app = FastAPI(
    title="Legal AI Judgement Prediction",
    description=(
        "Predict outcomes of US and Indian Supreme Court cases using "
        "domain-adaptive LLaMA-3 models + Qdrant RAG pipelines."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# ---------------------------------------------------------------------------
# CORS
# ---------------------------------------------------------------------------
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Routers
# ---------------------------------------------------------------------------
app.include_router(health.router, prefix="/api", tags=["Health"])
app.include_router(predict.router, prefix="/api", tags=["Prediction"])
app.include_router(vectordb.router, prefix="/api", tags=["Vector DB"])
