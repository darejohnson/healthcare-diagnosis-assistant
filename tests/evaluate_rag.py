"""
RAG EVALUATION SCRIPT
Goal: Measure retrieval and generation quality using RAGAS.
"""

import asyncio
import sys
from pathlib import Path
import json
from typing import List, Dict

from ragas import metrics

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root / "src"))

from datasets import Dataset
from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy, context_precision, context_recall #, context_relevancy

from health_rag.core.config import ProductionConfigManager
from health_rag.core.llm_client import MedicalLLMClient
from health_rag.knowledge.ingester import VectorStore, EmbeddingGenerator
from health_rag.knowledge.retriever import Retriever
from health_rag.rag.orchestrator import RAGOrchestrator

# ============= CONFIGURATION =============
EVAL_QUESTIONS_PATH = project_root / "data" / "eval_questions.json"
TOP_K = 5

# ============= LOAD OR CREATE TEST SET =============
def load_test_set() -> List[Dict]:
    """
    Load a test set of questions with ground truth answers.
    The file should be a JSON array of objects with "question" and "ground_truth" fields.
 
    """
    if not EVAL_QUESTIONS_PATH.exists():
        print(f"Test set file not found at {EVAL_QUESTIONS_PATH}. Please create it with sample questions and answers.")
        return []
    with open(EVAL_QUESTIONS_PATH, "r") as f:
        data = json.load(f)
        return data


# ============= GENERATE ANSWERS FOR TEST SET =============
async def generate_answers(orchestrator: RAGOrchestrator, test_set: List[Dict]) -> List[Dict]:
    """
    For each question, call orchestrator.answer() and collect:
    - question
    - answer (generated text)
    - contexts (list of retrieved chunk texts)
    - ground_truth (if available)
    """
    results = []
    for item in test_set:
        question = item["question"]
        ground_truth = item.get("reference", item.get("ground_truth", ""))
        print(f"Processing question: {question}")
        result = await orchestrator.answer(question, top_k=TOP_K)
        results.append({
            "question": question,
            "answer": result["answer"],
            "contexts": [chunk["text"] for chunk in result["sources"]],
            "reference": ground_truth,
        })
    return results


# ============= RUN RAGAS EVALUATION =============
def run_ragas_evaluation(data: List[Dict]):
    """
    Convert data to HuggingFace Dataset and run RAGAS evaluation.
    RAGAS expects columns: question, answer, contexts (list of strings), ground_truth (optional).
    """
    dataset = Dataset.from_list(data)
    result = evaluate(dataset, metrics = [faithfulness, answer_relevancy, context_precision, context_recall] #,context_relevancy
    )
    #results = evaluate(dataset, metrics)
    print("\nRAGAS Evaluation Results:")
    print(result)

    
# ============= MAIN =============
async def main():
    print("🔍 Loading test set...")
    test_set = load_test_set()
    if not test_set:
        print("No test set found. Please create data/eval_questions.json")
        return

    print("⚙️ Initializing RAG system...")
    config = ProductionConfigManager()
    llm = MedicalLLMClient(config)
    vector_store = VectorStore(persist_dir="data/chroma_db")
    embedder = EmbeddingGenerator()
    retriever = Retriever(vector_store, embedder)
    orchestrator = RAGOrchestrator(retriever, llm)

    print("🤖 Generating answers...")
    # questions = [item["question"] for item in test_set]
    results = await generate_answers(orchestrator, test_set)

    print("📊 Running RAGAS evaluation...")
    run_ragas_evaluation(results)

    print("✅ Evaluation complete!")

if __name__ == "__main__":
    asyncio.run(main())