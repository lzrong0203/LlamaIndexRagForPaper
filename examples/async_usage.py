"""Asynchronous usage example."""

import asyncio
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.core.document_loader import DocumentLoader
from src.core.index_builder import IndexBuilder
from src.core.query_engine import QueryEngine


async def main():
    """Async usage example."""
    print("=" * 80)
    print("LlamaIndex RAG for Papers - Async Usage Example")
    print("=" * 80)

    # 1. Load documents (synchronous)
    print("\n1. Loading documents...")
    loader = DocumentLoader()
    documents = loader.load_documents("./data/papers")
    print(f"   Loaded {len(documents)} documents")

    # 2. Build index (synchronous)
    print("\n2. Building index...")
    builder = IndexBuilder()
    index = builder.get_or_create_index(documents=documents)
    print("   Index ready")

    # 3. Create query engine
    engine = QueryEngine(index, similarity_top_k=5)

    # 4. Process multiple queries concurrently
    print("\n3. Processing multiple queries concurrently...")

    questions = [
        "What are the main findings?",
        "What methodology was used?",
        "What are the future research directions?",
        "What are the limitations?",
        "Who are the authors?",
    ]

    # Create async tasks for all queries
    tasks = [engine.aquery(question) for question in questions]

    # Execute all queries concurrently
    print("   Executing queries...")
    results = await asyncio.gather(*tasks)

    # Display results
    print("\n4. Results:")
    for i, (question, result) in enumerate(zip(questions, results), 1):
        print(f"\n   Query {i}: {question}")
        print(f"   Answer: {result['answer'][:200]}...")
        print(f"   Sources: {len(result['sources'])}")

    print("\n" + "=" * 80)
    print("Async example completed!")
    print(f"Processed {len(questions)} queries concurrently")
    print("=" * 80)


if __name__ == "__main__":
    asyncio.run(main())
