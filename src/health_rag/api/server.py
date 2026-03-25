"""
FASTAPI SERVER FOR HEALTHCARE RAG ASSISTANT
"""

import logging
from contextlib import asynccontextmanager
from typing import Optional, List

from fastapi import FastAPI, HTTPException, Depends
from pydantic import BaseModel, Field
import uvicorn

# Import existing components
from health_rag.core.llm_client import MedicalLLMClient
from health_rag.knowledge.ingester import VectorStore, EmbeddingGenerator
from health_rag.knowledge.retriever import Retriever
from health_rag.rag.orchestrator import RAGOrchestrator
from health_rag.core.config import ProductionConfigManager, LLMProvider

from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ============= REQUEST/RESPONSE MODELS =============
class QueryRequest(BaseModel):
    query: str = Field(..., description="Medical question to ask")
    top_k: int = Field(5, ge=1, le=20, description="Number of retrieved chunks")
    provider: Optional[str] = Field(None, description="LLM provider (openai, gemini)")

class Source(BaseModel):
    source: str
    page: int
    text: str

class QueryResponse(BaseModel):
    answer: str
    sources: List[Source]

class HealthResponse(BaseModel):
    status: str
    providers_configured: List[str]

# ============= DEPENDENCY: RAG ORCHESTRATOR =============
# We'll create a global instance on startup and reuse it

def get_rag_orchestrator() -> RAGOrchestrator:
    """
    - Initialize and return a singleton RAGOrchestrator.
    - Load config, vector store, embedder, retriever, LLM client.
    - Cache the instance to avoid reinitializing for each request.
    """
    _orchestrator = None
  
    return app.state.orchestrator
  

# ============= LIFESPAN MANAGEMENT =============
@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Startup and shutdown events.
    """
    # Startup
    logger.info("Starting Healthcare RAG Assistant API...")
    # Initialize RAG orchestrator (this will be cached in app state)
    config = ProductionConfigManager()
    llm = MedicalLLMClient(config)
    vector_store = VectorStore(persist_dir=str(PROJECT_ROOT / "data" / "chroma_db"))
    embedder = EmbeddingGenerator()
    retriever = Retriever(vector_store, embedder)
    orchestrator = RAGOrchestrator(retriever, llm)
    app.state.orchestrator = orchestrator
    logger.info("RAG orchestrator initialized.")
    yield
    # Shutdown
    logger.info("Shutting down...")

app = FastAPI(
    title="Healthcare RAG Assistant",
    description="Answer medical questions using evidence from WHO guidelines.",
    version="1.0.0",
    lifespan=lifespan
)

# ============= ENDPOINTS =============
@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check():
    """
    Check service health and list configured LLM providers.
    """
    providers = app.state.orchestrator.llm_client.config_manager.get_providers()
    return HealthResponse(
        status="ok", providers_configured=providers
        )

@app.post("/ask", response_model=QueryResponse, tags=["RAG"])
async def ask(request: QueryRequest):
    """
    Ask a medical question.
    """
    orchestrator = app.state.orchestrator
    # Map provider string to enum if provided
    provider_enum = None
    if request.provider:
        if request.provider.lower() == "openai":
            provider_enum = LLMProvider.OPENAI
        elif request.provider.lower() == "gemini":
            provider_enum = LLMProvider.GEMINI
        elif request.provider.lower() == "groq":
            provider_enum = LLMProvider.GROQ
        else:
            raise HTTPException(status_code=400, detail="Unsupported provider")

    try:
        result = await orchestrator.answer(
            query=request.query,
            top_k=request.top_k,
            provider=provider_enum
        )
        # Convert sources to Pydantic model
        sources = [
            Source(
                source=src["metadata"].get("source", "unknown"),
                page=src["metadata"].get("page", 0),
                text=src["text"]
            )
            for src in result.get("sources", [])
        ]
        return QueryResponse(answer=result["answer"], sources=sources)
    except Exception as e:
        logger.exception("Error during /ask")
        raise HTTPException(status_code=500, detail=str(e))

# ============= RUN WITH UVICORN =============
if __name__ == "__main__":
    uvicorn.run("server:app", host="0.0.0.0", port=8000, reload=True)