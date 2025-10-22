"""Advanced usage example with custom configuration."""

import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from llama_index.core.response_synthesizers import ResponseMode
from llama_index.llms.openai import OpenAI

from src.core.document_loader import DocumentLoader
from src.core.index_builder import IndexBuilder
from src.core.query_engine import QueryEngine


def main():
    """Advanced usage example."""
    print("=" * 80)
    print("LlamaIndex RAG for Papers - Advanced Usage Example")
    print("=" * 80)

    # 1. Custom document loading with specific chunk settings
    print("\n1. Loading documents with custom chunk settings...")
    loader = DocumentLoader(
        chunk_size=512,  # Smaller chunks for more granular retrieval
        chunk_overlap=100,  # Less overlap
    )

    documents = loader.load_documents("./data/papers")
    print(f"   Loaded {len(documents)} documents")

    nodes = loader.parse_nodes(documents)
    print(f"   Created {len(nodes)} nodes")

    # 2. Build index with custom collection name
    print("\n2. Building index with custom settings...")
    builder = IndexBuilder(collection_name="custom_papers")

    # Check if index already exists
    existing_index = builder.load_index()

    if existing_index:
        print("   Found existing index, loading...")
        index = existing_index
    else:
        print("   Creating new index...")
        index = builder.build_index(nodes, show_progress=True)

    # 3. Create query engine with custom LLM and settings
    print("\n3. Creating query engine with custom configuration...")

    # Custom LLM with specific parameters
    custom_llm = OpenAI(
        model="gpt-4-turbo-preview",
        temperature=0.1,  # Low temperature for more consistent answers
        max_tokens=500,  # Limit response length
    )

    engine = QueryEngine(
        index=index,
        llm=custom_llm,
        similarity_top_k=10,  # Retrieve more sources
        response_mode=ResponseMode.COMPACT,  # Compact response mode
    )

    # 4. Advanced querying
    print("\n4. Performing advanced queries...")

    # Retrieve relevant context without generating an answer
    print("\n   a) Retrieving relevant context only:")
    context = engine.get_relevant_context(
        "What are the key contributions?",
        max_chunks=3
    )
    print(f"      Retrieved {len(context)} characters of context")

    # Query with different parameters
    print("\n   b) Query with high precision (top-k=3):")
    engine.update_parameters(similarity_top_k=3)
    result1 = engine.query("What are the key contributions?")
    print(f"      Answer: {result1['answer'][:200]}...")

    # Query with more sources
    print("\n   c) Query with more sources (top-k=10):")
    engine.update_parameters(similarity_top_k=10)
    result2 = engine.query("What are the limitations?")
    print(f"      Answer: {result2['answer'][:200]}...")
    print(f"      Used {len(result2['sources'])} sources")

    # 5. Add more documents to existing index
    print("\n5. Demonstrating incremental indexing...")
    print("   (This would add new documents to the existing index)")

    # Example of how to add documents:
    # new_documents = loader.load_documents("./data/new_papers")
    # index = builder.add_documents_to_index(index, new_documents)

    # 6. Get index statistics
    print("\n6. Index statistics:")
    collections = builder.list_collections()
    print(f"   Available collections: {collections}")

    print("\n" + "=" * 80)
    print("Advanced example completed!")
    print("=" * 80)


if __name__ == "__main__":
    main()
