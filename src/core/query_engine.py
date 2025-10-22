"""Query engine for answering questions about papers."""

import logging
from typing import List, Optional, Dict, Any

from llama_index.core import VectorStoreIndex
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.retrievers import VectorIndexRetriever
from llama_index.core.response_synthesizers import ResponseMode, get_response_synthesizer
from llama_index.core.schema import NodeWithScore, QueryBundle
from llama_index.llms.openai import OpenAI

from src.config import settings

logger = logging.getLogger(__name__)


class QueryEngine:
    """Handles querying the indexed papers."""

    def __init__(
        self,
        index: VectorStoreIndex,
        llm: Optional[OpenAI] = None,
        similarity_top_k: int = 5,
        response_mode: ResponseMode = ResponseMode.COMPACT,
    ):
        """Initialize the query engine.

        Args:
            index: Vector store index to query
            llm: Language model to use for generation
            similarity_top_k: Number of top similar chunks to retrieve
            response_mode: Mode for response synthesis
        """
        self.index = index
        self.similarity_top_k = similarity_top_k
        self.response_mode = response_mode

        # Initialize LLM
        self.llm = llm or OpenAI(
            model=settings.openai_model,
            api_key=settings.openai_api_key,
        )

        # Create retriever
        self.retriever = VectorIndexRetriever(
            index=index,
            similarity_top_k=similarity_top_k,
        )

        # Create response synthesizer
        self.response_synthesizer = get_response_synthesizer(
            llm=self.llm,
            response_mode=response_mode,
        )

        # Create query engine
        self.query_engine = RetrieverQueryEngine(
            retriever=self.retriever,
            response_synthesizer=self.response_synthesizer,
        )

        logger.info(
            f"QueryEngine initialized with similarity_top_k={similarity_top_k}, "
            f"response_mode={response_mode}"
        )

    def query(self, question: str) -> Dict[str, Any]:
        """Query the indexed papers.

        Args:
            question: Question to answer

        Returns:
            Dictionary containing answer and sources
        """
        logger.info(f"Processing query: {question}")

        try:
            # Execute query
            response = self.query_engine.query(question)

            # Extract source information
            sources = []
            if response.source_nodes:
                for node in response.source_nodes:
                    source_info = {
                        "text": node.node.get_content(),
                        "score": node.score,
                        "metadata": node.node.metadata,
                    }
                    sources.append(source_info)

            result = {
                "answer": str(response),
                "sources": sources,
                "metadata": {
                    "num_sources": len(sources),
                    "model": settings.openai_model,
                },
            }

            logger.info(f"Query completed with {len(sources)} sources")

            return result

        except Exception as e:
            logger.error(f"Error processing query: {e}")
            raise

    async def aquery(self, question: str) -> Dict[str, Any]:
        """Asynchronously query the indexed papers.

        Args:
            question: Question to answer

        Returns:
            Dictionary containing answer and sources
        """
        logger.info(f"Processing async query: {question}")

        try:
            # Execute query
            response = await self.query_engine.aquery(question)

            # Extract source information
            sources = []
            if response.source_nodes:
                for node in response.source_nodes:
                    source_info = {
                        "text": node.node.get_content(),
                        "score": node.score,
                        "metadata": node.node.metadata,
                    }
                    sources.append(source_info)

            result = {
                "answer": str(response),
                "sources": sources,
                "metadata": {
                    "num_sources": len(sources),
                    "model": settings.openai_model,
                },
            }

            logger.info(f"Async query completed with {len(sources)} sources")

            return result

        except Exception as e:
            logger.error(f"Error processing async query: {e}")
            raise

    def retrieve(self, query: str) -> List[NodeWithScore]:
        """Retrieve relevant chunks without generating an answer.

        Args:
            query: Search query

        Returns:
            List of relevant nodes with scores
        """
        logger.info(f"Retrieving chunks for query: {query}")

        try:
            query_bundle = QueryBundle(query_str=query)
            nodes = self.retriever.retrieve(query_bundle)

            logger.info(f"Retrieved {len(nodes)} chunks")

            return nodes

        except Exception as e:
            logger.error(f"Error retrieving chunks: {e}")
            raise

    def get_relevant_context(self, query: str, max_chunks: Optional[int] = None) -> str:
        """Get relevant context for a query as a single string.

        Args:
            query: Search query
            max_chunks: Maximum number of chunks to include

        Returns:
            Concatenated relevant context
        """
        nodes = self.retrieve(query)

        if max_chunks:
            nodes = nodes[:max_chunks]

        context_parts = []
        for i, node in enumerate(nodes, 1):
            context_parts.append(f"[Source {i}]\n{node.node.get_content()}\n")

        return "\n".join(context_parts)

    def update_parameters(
        self,
        similarity_top_k: Optional[int] = None,
        response_mode: Optional[ResponseMode] = None,
    ):
        """Update query engine parameters.

        Args:
            similarity_top_k: Number of top similar chunks to retrieve
            response_mode: Mode for response synthesis
        """
        if similarity_top_k is not None:
            self.similarity_top_k = similarity_top_k
            self.retriever = VectorIndexRetriever(
                index=self.index,
                similarity_top_k=similarity_top_k,
            )

        if response_mode is not None:
            self.response_mode = response_mode
            self.response_synthesizer = get_response_synthesizer(
                llm=self.llm,
                response_mode=response_mode,
            )

        # Recreate query engine with updated components
        self.query_engine = RetrieverQueryEngine(
            retriever=self.retriever,
            response_synthesizer=self.response_synthesizer,
        )

        logger.info("Query engine parameters updated")
