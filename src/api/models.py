"""Pydantic models for API requests and responses."""

from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    """Request model for querying papers."""

    question: str = Field(..., description="Question to ask about the papers", min_length=1)
    top_k: Optional[int] = Field(
        default=5, description="Number of relevant chunks to retrieve", ge=1, le=20
    )


class Source(BaseModel):
    """Source information from a retrieved chunk."""

    text: str = Field(..., description="Text content of the source")
    score: float = Field(..., description="Relevance score")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Source metadata")


class QueryResponse(BaseModel):
    """Response model for query results."""

    answer: str = Field(..., description="Generated answer")
    sources: List[Source] = Field(default_factory=list, description="Source citations")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Query metadata")


class IndexStats(BaseModel):
    """Statistics about the index."""

    collection_name: str = Field(..., description="Name of the collection")
    document_count: Optional[int] = Field(None, description="Number of documents indexed")
    status: str = Field(..., description="Index status")


class UploadResponse(BaseModel):
    """Response model for document upload."""

    success: bool = Field(..., description="Whether upload was successful")
    message: str = Field(..., description="Status message")
    files_processed: int = Field(..., description="Number of files processed")
    nodes_created: int = Field(..., description="Number of nodes created")


class HealthResponse(BaseModel):
    """Health check response."""

    status: str = Field(..., description="Service status")
    version: str = Field(..., description="Application version")
    index_available: bool = Field(..., description="Whether index is available")


class ErrorResponse(BaseModel):
    """Error response model."""

    error: str = Field(..., description="Error message")
    detail: Optional[str] = Field(None, description="Detailed error information")
