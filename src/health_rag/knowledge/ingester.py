"""
MEDICAL PDF INGESTION PIPELINE
Goal: Load PDFs, chunk intelligently, generate embeddings, store in Chroma.
"""

import os
import hashlib
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
import tiktoken

# ============= CONFIGURATION (Use your existing config?) =============

CHUNK_SIZE = 1000     # Characters per chunk (splitter respects word/sentence boundaries)
CHUNK_OVERLAP = 200   # Character overlap between chunks
EMBEDDING_MODEL = "all-MiniLM-L6-v2"  # Free, local model
_BASE = Path(__file__).resolve().parent.parent.parent.parent
PDF_DIR = str(_BASE / "data" / "guidelines")
CHROMA_DB_DIR = str(_BASE / "data" / "chroma_db")

# ============= DATA MODELS =============
@dataclass
class DocumentChunk:
    """Represents a single chunk of a document with metadata."""
    text: str
    source_file: str
    page_number: int
    chunk_id: str
    metadata: Dict[str, Any]

# ============= PDF LOADER =============
class PDFLoader:
    """Loads PDFs and extracts text page by page."""
    
    def __init__(self, pdf_dir: str):
        self.pdf_dir = Path(pdf_dir)
    
    def load_all_pdfs(self) -> List[Dict[str, Any]]:
        """
        1. Use glob to find all .pdf files in self.pdf_dir
        2. For each PDF, call _extract_text_from_pdf
        3. Return a list of dicts: [{"file": "path.pdf", "pages": ["page1 text", ...]}, ...]
        """
        pdfs = []
        
        for pdf_path in self.pdf_dir.glob("*.pdf"):
            pages = self._extract_text_from_pdf(pdf_path)
            pdfs.append({"file": str(pdf_path), "pages": pages})
        
        return pdfs
    
    def _extract_text_from_pdf(self, pdf_path: Path) -> List[str]:
        """Extract text from each page of a PDF."""
        reader = PdfReader(pdf_path)
        pages = []
        for page_num, page in enumerate(reader.pages):
            text = page.extract_text()
            if text.strip():  # skip empty pages
                pages.append(text)
        return pages

# ============= CHUNKING =============
class MedicalChunker:
    """
    Chunks medical text intelligently.
    """
    
    def __init__(self, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP):
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=overlap,
        )

    def chunk_document(self, file_name: str, pages: List[str]) -> List[DocumentChunk]:
        chunks = []
        full_text = "\n\n".join(pages)

        texts = self.splitter.split_text(full_text)

        for i, chunk_text in enumerate(texts):
            chunk_id = hashlib.md5(f"{file_name}:{i}".encode()).hexdigest()
            chunk = DocumentChunk(
                text=chunk_text,
                source_file=file_name,
                page_number=0,
                chunk_id=chunk_id,
                metadata={"chunk_index": i},
            )
            chunks.append(chunk)
        return chunks

# ============= EMBEDDING GENERATOR =============
class EmbeddingGenerator:
    """Generates embeddings for text chunks using a local model."""
    
    def __init__(self, model_name: str = EMBEDDING_MODEL):
        self.model = SentenceTransformer(model_name)
        # Optional: token counter for cost estimation
        self.tokenizer = tiktoken.get_encoding("cl100k_base")  # OpenAI's tokenizer
    
    def generate(self, chunks: List[DocumentChunk]) -> List[List[float]]:
        """
        - Use self.model.encode() on a list of texts.
        - Return list of embedding vectors.
        """
        texts = [chunk.text for chunk in chunks]
        embeddings = self.model.encode(texts, show_progress_bar=True)
        return embeddings.tolist()
    
    def count_tokens(self, text: str) -> int:
        """Utility: count tokens for a given text."""
        return len(self.tokenizer.encode(text))

# ============= VECTOR DATABASE =============
class VectorStore:
    """Wrapper around Chroma DB for storing and retrieving chunks."""
    
    def __init__(self, persist_dir: str = CHROMA_DB_DIR):
        self.client = chromadb.PersistentClient(path=persist_dir)
        # Create or get a collection
        self.collection = self.client.get_or_create_collection(
            name="medical_guidelines",
            metadata={"hnsw:space": "cosine"}  # similarity metric
        )
    
    def add_chunks(self, chunks: List[DocumentChunk], embeddings: List[List[float]]):
        """
        Add chunks and their embeddings to Chroma.
        Chroma expects:
        - ids: list of unique strings
        - embeddings: list of vectors
        - metadatas: list of dicts (must be JSON serializable)
        - documents: list of original text strings
        """
        ids = [chunk.chunk_id for chunk in chunks]
        metadatas = [
            {
                "source": chunk.source_file,
                "page": chunk.page_number,
                **chunk.metadata
            }
            for chunk in chunks
        ]
        documents = [chunk.text for chunk in chunks]
        
        self.collection.upsert(
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas,
            ids=ids
        )
        print(f"Added {len(chunks)} chunks to vector DB.")
    
    def search(self, query_embedding: List[float], top_k: int = 5) -> List[Dict]:
        """Search for similar chunks."""
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            include=["documents", "metadatas", "distances"]
        )
        return results

# ============= MAIN PIPELINE =============
class IngestionPipeline:
    """Orchestrates the entire ingestion process."""
    
    def __init__(self, pdf_dir: str, persist_dir: str):
        self.loader = PDFLoader(pdf_dir)
        self.chunker = MedicalChunker()
        self.embedder = EmbeddingGenerator()
        self.vector_store = VectorStore(persist_dir)
    
    def run(self):
        """Execute the full pipeline."""
        print("Loading PDFs...")
        pdf_docs = self.loader.load_all_pdfs()

        all_chunks = []
        for doc in pdf_docs:
            print(f"  Processing {doc['file']}...")
            chunks = self.chunker.chunk_document(doc['file'], doc['pages'])
            all_chunks.extend(chunks)

        print(f"Generating embeddings for {len(all_chunks)} chunks...")
        embeddings = self.embedder.generate(all_chunks)

        print("Storing in vector database...")
        self.vector_store.add_chunks(all_chunks, embeddings)

        print("Ingestion complete!")

# ============= TEST THE PIPELINE =============
if __name__ == "__main__":
    
    print("Modules loaded successfully. Ready to ingest.")
    
    pipeline = IngestionPipeline(pdf_dir=PDF_DIR, persist_dir=CHROMA_DB_DIR)
    pipeline.run()