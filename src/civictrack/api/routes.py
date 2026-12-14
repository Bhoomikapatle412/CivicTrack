"""Versioned CivicTrack API routes."""

from __future__ import annotations

import logging
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Request, status

from src.civictrack.embeddings.service import EmbeddingError
from src.civictrack.generation.answer import GroundedAnswerError
from src.civictrack.generation.provider import GenerationProviderError
from src.civictrack.generation.service import CivicTrackQAService
from src.civictrack.vectorstore.qdrant_store import VectorStoreError

from src.civictrack.api.schemas import AskRequest, AskResponse


logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1", tags=["CivicTrack"])


def get_qa_service(request: Request) -> CivicTrackQAService:
    """Retrieve the injected QA service or report that the API is not ready."""
    qa_service = getattr(request.app.state, "qa_service", None)

    if qa_service is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="The CivicTrack question-answering service is not configured.",
        )

    return qa_service


@router.post(
    "/ask",
    response_model=AskResponse,
    summary="Ask a civic information question",
    description=(
        "Searches the indexed knowledge sources and returns a Hindi or English "
        "answer with citations. This endpoint does not submit or track complaints."
    ),
)
def ask_question(
    payload: AskRequest,
    qa_service: Annotated[CivicTrackQAService, Depends(get_qa_service)],
) -> dict[str, Any]:
    """Run the synchronous retrieval and generation pipeline in FastAPI's worker pool."""
    try:
        return qa_service.ask(
            payload.question,
            response_language=payload.response_language,
            document_id=payload.document_id,
            retrieval_language=payload.retrieval_language,
            top_k=payload.top_k,
        )
    except (GroundedAnswerError, GenerationProviderError) as exc:
        logger.warning("CivicTrack answer generation failed: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="CivicTrack could not generate a grounded answer. Please retry.",
        ) from exc
    except (EmbeddingError, VectorStoreError) as exc:
        logger.exception("CivicTrack retrieval dependency failed.")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="The CivicTrack knowledge retrieval service is temporarily unavailable.",
        ) from exc
    except Exception as exc:
        logger.exception("Unexpected CivicTrack API error.")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An unexpected error occurred while processing the question.",
        ) from exc
