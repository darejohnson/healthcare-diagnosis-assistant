import sys
from pathlib import Path

# Add project root to path so we can import from src
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root / "src"))

from health_rag.knowledge.ingester import VectorStore, EmbeddingGenerator
from health_rag.knowledge.retriever import Retriever

def main():
    # Use the same persistence directory as ingestion
    vector_store = VectorStore(persist_dir="data/chroma_db")
    embedder = EmbeddingGenerator()
    retriever = Retriever(vector_store, embedder)

    query = "What are first-line drugs for hypertension?"
    results = retriever.retrieve_with_scores(query, top_k=5)

    print(f"\nQuery: {query}\n")
    for i, r in enumerate(results):
        print(f"{i+1}. [Score: {r['score']:.4f}] {r['text'][:200]}...")

if __name__ == "__main__":
    main()