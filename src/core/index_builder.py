"""Index building and management for the RAG system."""

import logging
from pathlib import Path
from typing import List, Optional

from llama_index.core import (
    VectorStoreIndex,
    StorageContext,
    load_index_from_storage,
)
from llama_index.core.embeddings import BaseEmbedding
from llama_index.core.schema import BaseNode, Document
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore
import chromadb

from src.config import settings
from src.core.document_loader import DocumentLoader

logger = logging.getLogger(__name__)


class IndexBuilder:
    """Manages vector index creation and storage."""

    def __init__(
        self,
        embedding_model: Optional[BaseEmbedding] = None,
        vector_store_path: Optional[Path] = None,
        collection_name: Optional[str] = None,
    ):
        """Initialize the index builder.

        Args:
            embedding_model: Embedding model to use
            vector_store_path: Path to vector store
            collection_name: Name of the collection
        """
        self.embedding_model = embedding_model or OpenAIEmbedding(
            model=settings.openai_embedding_model,
            api_key=settings.openai_api_key,
        )

        self.vector_store_path = vector_store_path or settings.vector_store_path
        self.collection_name = collection_name or settings.collection_name

        # Initialize Chroma client
        self.chroma_client = chromadb.PersistentClient(path=str(self.vector_store_path))

        logger.info(
            f"IndexBuilder initialized with collection={self.collection_name}, "
            f"path={self.vector_store_path}"
        )

    def build_index(
        self,
        nodes: List[BaseNode],
        show_progress: bool = True,
    ) -> VectorStoreIndex:
        """Build a vector index from nodes.

        Args:
            nodes: List of nodes to index
            show_progress: Whether to show progress bar

        Returns:
            Vector store index
        """
        logger.info(f"Building index from {len(nodes)} nodes")

        try:
            # Get or create collection
            chroma_collection = self.chroma_client.get_or_create_collection(
                self.collection_name
            )

            # Create vector store
            vector_store = ChromaVectorStore(chroma_collection=chroma_collection)

            # Create storage context
            storage_context = StorageContext.from_defaults(vector_store=vector_store)

            # Build index
            index = VectorStoreIndex(
                nodes=nodes,
                storage_context=storage_context,
                embed_model=self.embedding_model,
                show_progress=show_progress,
            )

            logger.info("Index built successfully")

            return index

        except Exception as e:
            logger.error(f"Error building index: {e}")
            raise

    def build_index_from_documents(
        self,
        documents: List[Document],
        show_progress: bool = True,
    ) -> VectorStoreIndex:
        """Build a vector index from documents.

        Args:
            documents: List of documents to index
            show_progress: Whether to show progress bar

        Returns:
            Vector store index
        """
        logger.info(f"Building index from {len(documents)} documents")

        try:
            # Parse documents into nodes
            loader = DocumentLoader()
            nodes = loader.parse_nodes(documents)

            # Build index
            return self.build_index(nodes, show_progress=show_progress)

        except Exception as e:
            logger.error(f"Error building index from documents: {e}")
            raise

    def load_index(self) -> Optional[VectorStoreIndex]:
        """Load existing index from storage.

        Returns:
            Loaded index or None if not found
        """
        logger.info(f"Loading index from {self.vector_store_path}")

        try:
            # Get collection
            chroma_collection = self.chroma_client.get_collection(self.collection_name)

            # Create vector store
            vector_store = ChromaVectorStore(chroma_collection=chroma_collection)

            # Create index from vector store
            index = VectorStoreIndex.from_vector_store(
                vector_store=vector_store,
                embed_model=self.embedding_model,
            )

            logger.info("Index loaded successfully")

            return index

        except ValueError:
            logger.warning(f"Collection '{self.collection_name}' not found")
            return None
        except Exception as e:
            logger.error(f"Error loading index: {e}")
            raise

    def get_or_create_index(
        self,
        nodes: Optional[List[BaseNode]] = None,
        documents: Optional[List[Document]] = None,
        show_progress: bool = True,
    ) -> VectorStoreIndex:
        """Get existing index or create a new one.

        Args:
            nodes: Nodes to index if creating new
            documents: Documents to index if creating new
            show_progress: Whether to show progress bar

        Returns:
            Vector store index

        Raises:
            ValueError: If index doesn't exist and no nodes/documents provided
        """
        # Try to load existing index
        index = self.load_index()

        if index is not None:
            logger.info("Using existing index")
            return index

        logger.info("No existing index found, creating new one")

        # Create new index
        if nodes is not None:
            return self.build_index(nodes, show_progress=show_progress)
        elif documents is not None:
            return self.build_index_from_documents(documents, show_progress=show_progress)
        else:
            raise ValueError("No existing index found and no nodes/documents provided")

    def add_documents_to_index(
        self,
        index: VectorStoreIndex,
        documents: List[Document],
    ) -> VectorStoreIndex:
        """Add documents to an existing index.

        Args:
            index: Existing index
            documents: Documents to add

        Returns:
            Updated index
        """
        logger.info(f"Adding {len(documents)} documents to index")

        try:
            # Parse documents into nodes
            loader = DocumentLoader()
            nodes = loader.parse_nodes(documents)

            # Insert nodes into index
            for node in nodes:
                index.insert_nodes([node])

            logger.info("Documents added successfully")

            return index

        except Exception as e:
            logger.error(f"Error adding documents to index: {e}")
            raise

    def delete_collection(self):
        """Delete the collection from the vector store."""
        logger.info(f"Deleting collection: {self.collection_name}")

        try:
            self.chroma_client.delete_collection(self.collection_name)
            logger.info("Collection deleted successfully")

        except Exception as e:
            logger.error(f"Error deleting collection: {e}")
            raise

    def list_collections(self) -> List[str]:
        """List all collections in the vector store.

        Returns:
            List of collection names
        """
        try:
            collections = self.chroma_client.list_collections()
            return [c.name for c in collections]

        except Exception as e:
            logger.error(f"Error listing collections: {e}")
            raise
