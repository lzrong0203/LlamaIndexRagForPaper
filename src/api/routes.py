"""API routes for the RAG system."""

import logging
from pathlib import Path
from typing import List
import shutil

from fastapi import APIRouter, HTTPException, UploadFile, File, Depends
from fastapi.responses import JSONResponse

from src.api.models import (
    QueryRequest,
    QueryResponse,
    IndexStats,
    UploadResponse,
    HealthResponse,
    Source,
)
from src.config import settings
from src.core.document_loader import DocumentLoader
from src.core.index_builder import IndexBuilder
from src.core.query_engine import QueryEngine

logger = logging.getLogger(__name__)

router = APIRouter()

# Global instances (will be initialized in main.py)
_index_builder: IndexBuilder = None
_query_engine: QueryEngine = None


def set_global_instances(index_builder: IndexBuilder, query_engine: QueryEngine):
    """Set global instances for the API."""
    global _index_builder, _query_engine
    _index_builder = index_builder
    _query_engine = query_engine


def get_query_engine() -> QueryEngine:
    """Dependency to get query engine."""
    if _query_engine is None:
        raise HTTPException(status_code=503, detail="Query engine not initialized")
    return _query_engine


def get_index_builder() -> IndexBuilder:
    """Dependency to get index builder."""
    if _index_builder is None:
        raise HTTPException(status_code=503, detail="Index builder not initialized")
    return _index_builder


@router.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    return HealthResponse(
        status="healthy",
        version=settings.app_version,
        index_available=_query_engine is not None,
    )


@router.post("/query", response_model=QueryResponse)
async def query_papers(
    request: QueryRequest,
    query_engine: QueryEngine = Depends(get_query_engine),
):
    """Query the indexed papers.

    Args:
        request: Query request
        query_engine: Query engine instance

    Returns:
        Query response with answer and sources
    """
    try:
        logger.info(f"Received query: {request.question}")

        # Update top_k if provided
        if request.top_k:
            query_engine.update_parameters(similarity_top_k=request.top_k)

        # Execute query
        result = await query_engine.aquery(request.question)

        # Convert to response model
        sources = [Source(**source) for source in result["sources"]]

        return QueryResponse(
            answer=result["answer"],
            sources=sources,
            metadata=result["metadata"],
        )

    except Exception as e:
        logger.error(f"Error processing query: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/upload", response_model=UploadResponse)
async def upload_papers(
    files: List[UploadFile] = File(...),
    index_builder: IndexBuilder = Depends(get_index_builder),
):
    """Upload and index paper files.

    Args:
        files: List of files to upload
        index_builder: Index builder instance

    Returns:
        Upload response with status
    """
    try:
        logger.info(f"Received {len(files)} files for upload")

        # Create upload directory
        upload_dir = Path("./data/papers")
        upload_dir.mkdir(parents=True, exist_ok=True)

        # Save uploaded files
        saved_files = []
        for file in files:
            file_path = upload_dir / file.filename
            with file_path.open("wb") as buffer:
                shutil.copyfileobj(file.file, buffer)
            saved_files.append(file_path)
            logger.info(f"Saved file: {file.filename}")

        # Load and index documents
        loader = DocumentLoader()
        documents = []
        for file_path in saved_files:
            doc = loader.load_single_document(file_path)
            documents.append(doc)

        nodes = loader.parse_nodes(documents)

        # Get existing index or create new one
        index = index_builder.load_index()
        if index is not None:
            # Add to existing index
            index_builder.add_documents_to_index(index, documents)
        else:
            # Create new index
            index = index_builder.build_index_from_documents(documents)

        # Update global query engine
        global _query_engine
        _query_engine = QueryEngine(index)

        return UploadResponse(
            success=True,
            message=f"Successfully uploaded and indexed {len(files)} files",
            files_processed=len(files),
            nodes_created=len(nodes),
        )

    except Exception as e:
        logger.error(f"Error uploading files: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/index/stats", response_model=IndexStats)
async def get_index_stats(
    index_builder: IndexBuilder = Depends(get_index_builder),
):
    """Get index statistics.

    Args:
        index_builder: Index builder instance

    Returns:
        Index statistics
    """
    try:
        collections = index_builder.list_collections()

        if index_builder.collection_name in collections:
            status = "ready"
        else:
            status = "not_initialized"

        return IndexStats(
            collection_name=index_builder.collection_name,
            status=status,
        )

    except Exception as e:
        logger.error(f"Error getting index stats: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.delete("/index")
async def delete_index(
    index_builder: IndexBuilder = Depends(get_index_builder),
):
    """Delete the current index.

    Args:
        index_builder: Index builder instance

    Returns:
        Success message
    """
    try:
        logger.info("Deleting index")
        index_builder.delete_collection()

        # Clear global query engine
        global _query_engine
        _query_engine = None

        return JSONResponse(
            content={
                "success": True,
                "message": f"Index '{index_builder.collection_name}' deleted successfully",
            }
        )

    except Exception as e:
        logger.error(f"Error deleting index: {e}")
        raise HTTPException(status_code=500, detail=str(e))
