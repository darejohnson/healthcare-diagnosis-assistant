# paste this in a quick_inspect.py or just run in python shell
import chromadb
from pathlib import Path

_BASE = Path("c:/Users/Dell/Desktop/projects/healthcare-diagnosis-assistant")
client = chromadb.PersistentClient(path=str(_BASE / "data" / "chroma_db"))

collection = client.get_collection("medical_guidelines")

# How many chunks total?
print(f"Total chunks: {collection.count()}")

# Peek at the first 3 chunks
results = collection.peek(limit=3)
for i, doc in enumerate(results["documents"]):
    print(f"\n--- Chunk {i+1} ---")
    print(doc[:10000])  # first 300 characters
    print(f"Metadata: {results['metadatas'][i]}")



