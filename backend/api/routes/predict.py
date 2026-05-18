"""
Prediction endpoints for both legal AI approaches.
"""
from __future__ import annotations

import logging
from typing import Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)
router = APIRouter()


# ---------------------------------------------------------------------------
# Request / Response schemas
# ---------------------------------------------------------------------------

class PredictRequest(BaseModel):
    case_text: str = Field(
        ...,
        min_length=50,
        description="The legal case text to analyse and predict an outcome for.",
        examples=[
            "The defendant was charged with assault under IPC Section 351. "
            "The incident occurred on 14 March 2023 when..."
        ],
    )
    approach: Literal["us", "indian"] = Field(
        ...,
        description="Which RAG pipeline to use: 'us' (Approach 1) or 'indian' (Approach 2).",
    )
    top_k: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Number of law chunks to retrieve from Qdrant.",
    )


class RetrievedLaw(BaseModel):
    section: str = ""
    page: str = ""
    content: str


class PredictResponse(BaseModel):
    approach: str
    prediction: str
    retrieved_laws: list[dict]


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@router.post("/predict", response_model=PredictResponse)
async def predict_outcome(req: PredictRequest):
    """
    Predict the outcome of a legal case using the selected RAG + LLM pipeline.

    - **us**: Approach 1 — US Code knowledge base + LoRA-tuned LLaMA-3.
    - **indian**: Approach 2 — Indian Penal Code knowledge base + pre-trained + LoRA-tuned LLaMA-3.
    """
    try:
        if req.approach == "us":
            from src.rag.us_rag import predict
        else:
            from src.rag.indian_rag import predict

        result = predict(case_text=req.case_text, top_k=req.top_k)
        return PredictResponse(**result)

    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except Exception as exc:
        logger.exception("Prediction failed")
        raise HTTPException(status_code=500, detail=f"Prediction error: {exc}")
