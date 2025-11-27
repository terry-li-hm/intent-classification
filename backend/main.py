"""
FastAPI application for the Bank Intent Classification Service.

Inspired by llm-council's main.py - provides REST API for classification.
"""
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from .config import BANK_INTENTS, CLASSIFICATION_CONFIG
from .classifier import classify, classify_batch, IntentResult
from .embeddings import get_intent_index, get_faq_index
from .faqs import BANK_FAQS


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan handler."""
    print("Bank Intent Classification Service starting...")
    # Pre-build the embedding indexes at startup
    await get_intent_index()
    await get_faq_index()
    yield
    print("Bank Intent Classification Service shutting down...")


app = FastAPI(
    title="Bank Intent Classification API",
    description="AI-powered intent classification for bank chatbots",
    version="0.1.0",
    lifespan=lifespan,
)

# CORS middleware for frontend integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Request/Response models
class ClassifyRequest(BaseModel):
    """Request to classify a customer message."""

    message: str = Field(..., min_length=1, description="Customer message to classify")
    use_ensemble: bool = Field(
        default=False, description="Use multiple models for higher confidence"
    )
    use_retrieval: bool = Field(
        default=False, description="Use embedding retrieval for scalability (recommended for 50+ intents)"
    )
    use_faqs: bool = Field(
        default=False, description="Enable FAQ matching (direct match + similar FAQs)"
    )
    extract_slots: bool = Field(
        default=True, description="Extract slot values from message"
    )


class ClassifyResponse(BaseModel):
    """Classification result."""

    intent: str
    confidence: float
    reasoning: str
    alternatives: list[dict] = []
    slots: dict = {}
    ensemble_votes: dict | None = None
    priority: str | None = None
    retrieval_candidates: list | None = None
    faq_match: dict | None = None
    similar_faqs: list | None = None


class BatchClassifyRequest(BaseModel):
    """Request to classify multiple messages."""

    messages: list[str] = Field(..., min_items=1, max_items=100)
    use_ensemble: bool = False


class IntentInfo(BaseModel):
    """Information about an intent."""

    key: str
    description: str
    examples: list[str]
    slots: list[str]
    priority: str | None = None


# Endpoints
@app.get("/")
async def root():
    """Health check endpoint."""
    return {
        "service": "Bank Intent Classification",
        "status": "healthy",
        "version": "0.1.0",
    }


@app.get("/api/intents", response_model=list[IntentInfo])
async def list_intents():
    """List all supported intents with their descriptions."""
    return [
        IntentInfo(
            key=key,
            description=data["description"],
            examples=data["examples"],
            slots=data.get("slots", []),
            priority=data.get("priority"),
        )
        for key, data in BANK_INTENTS.items()
    ]


@app.post("/api/classify", response_model=ClassifyResponse)
async def classify_message(request: ClassifyRequest):
    """
    Classify a single customer message.

    Returns the most likely intent with confidence score,
    alternative intents, and extracted slot values.
    """
    try:
        result: IntentResult = await classify(
            message=request.message,
            use_ensemble=request.use_ensemble,
            use_retrieval=request.use_retrieval,
            use_faqs=request.use_faqs,
            extract_slots_flag=request.extract_slots,
        )
        return ClassifyResponse(**result.to_dict())

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Classification failed: {str(e)}")


@app.post("/api/classify/batch", response_model=list[ClassifyResponse])
async def classify_messages_batch(request: BatchClassifyRequest):
    """
    Classify multiple messages in parallel.

    Useful for processing conversation history or testing.
    """
    try:
        results = await classify_batch(
            messages=request.messages,
            use_ensemble=request.use_ensemble,
        )
        return [ClassifyResponse(**r.to_dict()) for r in results]

    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Batch classification failed: {str(e)}"
        )


@app.get("/api/faqs")
async def list_faqs():
    """List all FAQs with their associated intents."""
    return [
        {
            "id": faq["id"],
            "question": faq["question"],
            "answer": faq["answer"],
            "intent": faq["intent"],
        }
        for faq in BANK_FAQS
    ]


@app.get("/api/config")
async def get_config():
    """Get current classification configuration."""
    return {
        "confidence_threshold": CLASSIFICATION_CONFIG["confidence_threshold"],
        "use_ensemble_default": CLASSIFICATION_CONFIG["use_ensemble"],
        "extract_slots_default": CLASSIFICATION_CONFIG["extract_slots"],
        "top_k": CLASSIFICATION_CONFIG["top_k"],
        "num_intents": len(BANK_INTENTS),
        "num_faqs": len(BANK_FAQS),
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8002)
