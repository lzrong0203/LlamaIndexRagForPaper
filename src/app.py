"""FastAPI application setup."""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.api.routes import router, set_global_instances
from src.config import settings
from src.core.index_builder import IndexBuilder
from src.core.query_engine import QueryEngine
from src.utils.logging_config import setup_logging

logger = logging.getLogger(__name__)

# Global instances
index_builder: IndexBuilder = None
query_engine: QueryEngine = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager."""
    # Startup
    logger.info("Starting application...")

    # Initialize index builder
    global index_builder
    index_builder = IndexBuilder()

    # Try to load existing index
    index = index_builder.load_index()

    if index is not None:
        logger.info("Loaded existing index")
        global query_engine
        query_engine = QueryEngine(index)
    else:
        logger.info("No existing index found. Index will be created when documents are uploaded.")

    # Set global instances for API
    set_global_instances(index_builder, query_engine)

    logger.info("Application started successfully")

    yield

    # Shutdown
    logger.info("Shutting down application...")


def create_app() -> FastAPI:
    """Create and configure the FastAPI application.

    Returns:
        FastAPI application instance
    """
    # Setup logging
    setup_logging()

    # Create FastAPI app
    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description="A RAG system for academic paper retrieval and Q&A using LlamaIndex",
        lifespan=lifespan,
    )

    # Add CORS middleware
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],  # In production, specify exact origins
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Include routers
    app.include_router(router, prefix="/api/v1", tags=["RAG"])

    return app


# Create app instance
app = create_app()
