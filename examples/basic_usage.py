"""Basic usage example for the RAG system."""

import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.core.document_loader import DocumentLoader
from src.core.index_builder import IndexBuilder
from src.core.query_engine import QueryEngine


def main():
    """Basic usage example."""
    print("=" * 80)
    print("LlamaIndex RAG for Papers - Basic Usage Example")
    print("=" * 80)

    # 1. Load documents
    print("\n1. Loading documents...")
    loader = DocumentLoader()
    documents = loader.load_documents("./data/papers")
    print(f"   Loaded {len(documents)} documents")

    # 2. Build index
    print("\n2. Building index...")
    builder = IndexBuilder()
    index = builder.build_index_from_documents(documents, show_progress=True)
    print("   Index built successfully")

    # 3. Query the index
    print("\n3. Querying the index...")
    engine = QueryEngine(index, similarity_top_k=3)

    questions = [
        "What are the main findings of the research?",
        "What methodology was used in the study?",
        "What are the limitations mentioned?",
    ]

    for i, question in enumerate(questions, 1):
        print(f"\n   Question {i}: {question}")
        result = engine.query(question)

        print(f"   Answer: {result['answer']}\n")

        print(f"   Sources ({len(result['sources'])}):")
        for j, source in enumerate(result["sources"], 1):
            print(f"      {j}. Score: {source['score']:.4f}")
            print(f"         {source['text'][:150]}...\n")

    print("=" * 80)
    print("Example completed!")
    print("=" * 80)


if __name__ == "__main__":
    main()
