import asyncio
import sys
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.append(str(project_root / "src"))

from health_rag.core.config import ProductionConfigManager
from health_rag.core.llm_client import MedicalLLMClient
from health_rag.knowledge.ingester import VectorStore, EmbeddingGenerator
from health_rag.knowledge.retriever import Retriever
from health_rag.rag.orchestrator import RAGOrchestrator

async def main():
    # Setup
    config = ProductionConfigManager()
    llm = MedicalLLMClient(config)
    vector_store = VectorStore(persist_dir="data/chroma_db")
    embedder = EmbeddingGenerator()
    retriever = Retriever(vector_store, embedder)
    rag = RAGOrchestrator(retriever, llm)

    query = "Which drug classes are recommended for hypertension treatment?"
    result = await rag.answer(query, top_k=3)

    print(f"\nQuery: {query}\n")
    print(f"Answer: {result['answer']}\n")
    print("Sources:")
    for src in result['sources']:
        print(f"- {src['metadata']['source']} (page {src['metadata']['page']}): {src['text'][:100]}...")

if __name__ == "__main__":
    asyncio.run(main())