"""
RAG ORCHESTRATOR
Goal: Combine retrieval and LLM generation to produce evidence-grounded answers.

Pure Python implementation — no LangChain abstractions.
Data flow: retrieve → format context → build prompt string → call LLM → return answer.
"""

import logging
from typing import Optional, List, Dict

from health_rag.knowledge.retriever import Retriever
from health_rag.core.llm_client import MedicalLLMClient
from health_rag.core.config import LLMProvider

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are a clinical decision support assistant grounded in WHO medical guidelines.
Answer the question using ONLY the context provided below.
- If the context does not contain enough information, say so explicitly.
- Cite sources by reference number, e.g. [1], [2].
- Be concise and clinically precise."""


class RAGOrchestrator:
    """
    Orchestrates the RAG pipeline: retrieve → format context → build prompt → generate → return answer.
    """

    def __init__(self, retriever: Retriever, llm_client: MedicalLLMClient):
        self.retriever = retriever
        self.llm_client = llm_client

    def _format_context(self, chunks: List[Dict]) -> str:
        """
        Format retrieved chunks into a numbered context block with source citations.
        Each entry is prefixed with [N] so the LLM can reference it.
        """
        parts = []
        for i, chunk in enumerate(chunks, 1):
            source = chunk["metadata"].get("source", "unknown source")
            page = chunk["metadata"].get("page", "?")
            parts.append(f"[{i}] (Source: {source}, page {page})\n{chunk['text']}")
        return "\n\n".join(parts)

    def _build_prompt(self, question: str, context: str) -> str:
        """
        Assemble the full prompt string from system instructions, context, and question.
        Plain f-string — no framework needed.
        """
        return (
            f"{SYSTEM_PROMPT}\n\n"
            f"Context:\n{context}\n\n"
            f"Question: {question}"
        )

    async def answer(
        self,
        query: str,
        top_k: int = 5,
        provider: Optional[LLMProvider] = None,
    ) -> Dict:
        """
        Main entry point: retrieve relevant chunks, build context, call LLM,
        and return the answer with its source chunks.

        Returns:
            {
                "answer":  str            — the LLM's response,
                "sources": List[Dict]     — retrieved chunks (text + metadata),
                "query":   str            — the original query,
            }
        """
        # 1. Retrieve relevant chunks from the vector DB
        chunks = self.retriever.retrieve(query, top_k=top_k)

        # 2. Format chunks into a numbered context block
        context = self._format_context(chunks)

        # 3. Build the full prompt string
        prompt = self._build_prompt(query, context)

        # 4. Call the LLM directly — no framework wrapper
        response_text = await self.llm_client.generate(prompt, provider=provider)

        return {
            "answer": response_text,
            "sources": chunks,
            "query": query,
        }
