"""Document loading and processing for academic papers."""

import logging
from pathlib import Path
from typing import List, Optional

from llama_index.core import SimpleDirectoryReader, Document
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.schema import BaseNode

from src.config import settings

logger = logging.getLogger(__name__)


class DocumentLoader:
    """Handles loading and processing of academic papers."""

    def __init__(
        self,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None,
    ):
        """Initialize the document loader.

        Args:
            chunk_size: Size of text chunks for splitting
            chunk_overlap: Overlap between chunks
        """
        self.chunk_size = chunk_size or settings.chunk_size
        self.chunk_overlap = chunk_overlap or settings.chunk_overlap

        self.node_parser = SentenceSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
        )

        logger.info(
            f"DocumentLoader initialized with chunk_size={self.chunk_size}, "
            f"chunk_overlap={self.chunk_overlap}"
        )

    def load_documents(self, input_dir: str | Path) -> List[Document]:
        """Load documents from a directory.

        Args:
            input_dir: Path to directory containing documents

        Returns:
            List of loaded documents

        Raises:
            ValueError: If directory doesn't exist or is empty
        """
        input_path = Path(input_dir)

        if not input_path.exists():
            raise ValueError(f"Directory not found: {input_path}")

        if not input_path.is_dir():
            raise ValueError(f"Path is not a directory: {input_path}")

        logger.info(f"Loading documents from: {input_path}")

        try:
            # Load documents with automatic file type detection
            reader = SimpleDirectoryReader(
                input_dir=str(input_path),
                recursive=True,
                required_exts=[".pdf", ".docx", ".txt", ".md"],
            )
            documents = reader.load_data()

            if not documents:
                raise ValueError(f"No documents found in: {input_path}")

            logger.info(f"Loaded {len(documents)} documents")

            # Add metadata
            for doc in documents:
                if not doc.metadata:
                    doc.metadata = {}
                doc.metadata["source_dir"] = str(input_path)

            return documents

        except Exception as e:
            logger.error(f"Error loading documents: {e}")
            raise

    def load_single_document(self, file_path: str | Path) -> Document:
        """Load a single document file.

        Args:
            file_path: Path to the document file

        Returns:
            Loaded document

        Raises:
            ValueError: If file doesn't exist
        """
        file_path = Path(file_path)

        if not file_path.exists():
            raise ValueError(f"File not found: {file_path}")

        if not file_path.is_file():
            raise ValueError(f"Path is not a file: {file_path}")

        logger.info(f"Loading document: {file_path}")

        try:
            reader = SimpleDirectoryReader(input_files=[str(file_path)])
            documents = reader.load_data()

            if not documents:
                raise ValueError(f"Failed to load document: {file_path}")

            document = documents[0]

            # Add metadata
            if not document.metadata:
                document.metadata = {}
            document.metadata["file_name"] = file_path.name
            document.metadata["file_path"] = str(file_path)

            logger.info(f"Successfully loaded document: {file_path.name}")

            return document

        except Exception as e:
            logger.error(f"Error loading document {file_path}: {e}")
            raise

    def parse_nodes(self, documents: List[Document]) -> List[BaseNode]:
        """Parse documents into nodes (chunks).

        Args:
            documents: List of documents to parse

        Returns:
            List of nodes
        """
        logger.info(f"Parsing {len(documents)} documents into nodes")

        try:
            nodes = self.node_parser.get_nodes_from_documents(documents)
            logger.info(f"Created {len(nodes)} nodes from documents")
            return nodes

        except Exception as e:
            logger.error(f"Error parsing nodes: {e}")
            raise

    def load_and_parse(self, input_dir: str | Path) -> List[BaseNode]:
        """Load documents and parse into nodes in one step.

        Args:
            input_dir: Path to directory containing documents

        Returns:
            List of nodes
        """
        documents = self.load_documents(input_dir)
        nodes = self.parse_nodes(documents)
        return nodes

    def load_and_parse_single(self, file_path: str | Path) -> List[BaseNode]:
        """Load a single document and parse into nodes.

        Args:
            file_path: Path to the document file

        Returns:
            List of nodes
        """
        document = self.load_single_document(file_path)
        nodes = self.parse_nodes([document])
        return nodes
