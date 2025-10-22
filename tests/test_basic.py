"""Basic tests for the RAG system."""

import pytest
from pathlib import Path

from src.core.document_loader import DocumentLoader
from src.config import settings


def test_document_loader_initialization():
    """Test DocumentLoader initialization."""
    loader = DocumentLoader()
    assert loader.chunk_size == settings.chunk_size
    assert loader.chunk_overlap == settings.chunk_overlap


def test_document_loader_custom_params():
    """Test DocumentLoader with custom parameters."""
    chunk_size = 512
    chunk_overlap = 100

    loader = DocumentLoader(chunk_size=chunk_size, chunk_overlap=chunk_overlap)

    assert loader.chunk_size == chunk_size
    assert loader.chunk_overlap == chunk_overlap


def test_load_nonexistent_directory():
    """Test loading from non-existent directory."""
    loader = DocumentLoader()

    with pytest.raises(ValueError, match="Directory not found"):
        loader.load_documents("/nonexistent/path")


def test_load_file_as_directory():
    """Test loading when path is a file, not directory."""
    loader = DocumentLoader()

    # Create a temporary file
    temp_file = Path("/tmp/test_file.txt")
    temp_file.write_text("test")

    with pytest.raises(ValueError, match="not a directory"):
        loader.load_documents(temp_file)

    # Clean up
    temp_file.unlink()


# Note: More comprehensive tests would require mocking OpenAI API calls
# or using test fixtures with actual documents
