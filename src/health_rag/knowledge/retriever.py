"""
RETRIEVER MODULE
Goal: Given a user query, embed it and retrieve the most relevant chunks from the vector DB.
"""

import logging
from typing import List, Dict, Any

# We'll reuse the embedding generator and vector store from ingestion
from .ingester import EmbeddingGenerator, VectorStore  # Note: relative import

logger = logging.getLogger(__name__)

class Retriever:
    """
    Handles embedding of queries and retrieval from the vector database.
    """

    def __init__(self, vector_store: VectorStore, embedder: EmbeddingGenerator):
        """
        - Initialize with a vector store and an embedder, and
        Store them as instance variables.
        """
        self.vector_store = vector_store
        self.embedder = embedder
        


    def embed_query(self, query: str) -> List[float]:
        """
        - Generate an embedding for the query.
        - Use self.embedder.model.encode().
        - Return the embedding as a list of floats.
        """

        embedding = self.embedder.model.encode(query)
        return embedding
        

    def retrieve(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """
        Steps:
        - Embed the query using embed_query().
        - Call self.vector_store.collection.query() with the embedding.
        - Return a list of chunks with text, metadata, and similarity score.
        """
        
        query_emb = self.embed_query(query)
        results = self.vector_store.collection.query(
            query_embeddings=[query_emb],
            n_results=top_k,
            include=["documents", "metadatas"]
        )
        chunks = []
        for i in range(len(results['ids'][0])):
            chunks.append({
                "id": results['ids'][0][i],
                "text": results['documents'][0][i],
                "metadata": results['metadatas'][0][i]
                    })
        return chunks


    def retrieve_with_scores(self, query: str, top_k: int = 5) -> List[Dict]:
        """
        Same as retrieve but includes similarity scores.
        Useful for debugging or re-ranking.
        """
        query_emb = self.embed_query(query)
        results = self.vector_store.collection.query(
            query_embeddings=[query_emb],
            n_results=top_k,
            include=["documents", "metadatas", "distances"]
        )
        # Format results (Chroma returns nested lists)
        chunks = []
        for i in range(len(results['ids'][0])):
            chunks.append({
                "id": results['ids'][0][i],
                "text": results['documents'][0][i],
                "metadata": results['metadatas'][0][i],
                "score": results['distances'][0][i]  # lower is closer
            })
        return chunks