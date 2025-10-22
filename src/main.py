"""Main entry point for the application."""

import logging
from pathlib import Path

import typer
import uvicorn
from rich.console import Console
from rich.table import Table

from src.config import settings
from src.core.document_loader import DocumentLoader
from src.core.index_builder import IndexBuilder
from src.core.query_engine import QueryEngine
from src.utils.logging_config import setup_logging

# Initialize CLI app
app = typer.Typer(help="LlamaIndex RAG for Papers - CLI")
console = Console()

# Setup logging
setup_logging()
logger = logging.getLogger(__name__)


@app.command()
def serve(
    host: str = typer.Option(None, help="Host to bind to"),
    port: int = typer.Option(None, help="Port to bind to"),
    reload: bool = typer.Option(False, help="Enable auto-reload"),
):
    """Start the API server."""
    host = host or settings.api_host
    port = port or settings.api_port
    reload = reload or settings.api_reload

    console.print(f"[bold green]Starting API server on {host}:{port}[/bold green]")

    uvicorn.run(
        "src.app:app",
        host=host,
        port=port,
        reload=reload,
    )


@app.command()
def index(
    input_dir: Path = typer.Argument(..., help="Directory containing papers to index"),
    rebuild: bool = typer.Option(False, "--rebuild", help="Rebuild index from scratch"),
):
    """Index papers from a directory."""
    console.print(f"[bold]Indexing papers from: {input_dir}[/bold]")

    try:
        # Initialize components
        loader = DocumentLoader()
        builder = IndexBuilder()

        # Delete existing index if rebuild requested
        if rebuild:
            console.print("[yellow]Rebuilding index from scratch...[/yellow]")
            try:
                builder.delete_collection()
            except Exception:
                pass  # Collection might not exist

        # Load and parse documents
        with console.status("[bold green]Loading documents..."):
            documents = loader.load_documents(input_dir)
            console.print(f"[green]Loaded {len(documents)} documents[/green]")

        # Build index
        with console.status("[bold green]Building index..."):
            nodes = loader.parse_nodes(documents)
            index = builder.build_index(nodes, show_progress=True)
            console.print(f"[green]Created {len(nodes)} nodes[/green]")

        console.print("[bold green]Indexing completed successfully![/bold green]")

    except Exception as e:
        console.print(f"[bold red]Error: {e}[/bold red]")
        raise typer.Exit(1)


@app.command()
def query(
    question: str = typer.Argument(..., help="Question to ask"),
    top_k: int = typer.Option(5, "--top-k", "-k", help="Number of sources to retrieve"),
):
    """Query the indexed papers."""
    console.print(f"[bold]Question:[/bold] {question}\n")

    try:
        # Initialize components
        builder = IndexBuilder()
        index = builder.load_index()

        if index is None:
            console.print("[bold red]Error: No index found. Please index documents first.[/bold red]")
            raise typer.Exit(1)

        # Create query engine and execute query
        engine = QueryEngine(index, similarity_top_k=top_k)

        with console.status("[bold green]Searching..."):
            result = engine.query(question)

        # Display answer
        console.print("[bold green]Answer:[/bold green]")
        console.print(result["answer"])
        console.print()

        # Display sources
        if result["sources"]:
            console.print(f"[bold]Sources ({len(result['sources'])}):[/bold]")

            table = Table(show_header=True, header_style="bold magenta")
            table.add_column("#", style="dim", width=3)
            table.add_column("Score", justify="right", width=8)
            table.add_column("Text", width=80)

            for i, source in enumerate(result["sources"], 1):
                table.add_row(
                    str(i),
                    f"{source['score']:.4f}",
                    source["text"][:200] + "..." if len(source["text"]) > 200 else source["text"],
                )

            console.print(table)

    except Exception as e:
        console.print(f"[bold red]Error: {e}[/bold red]")
        raise typer.Exit(1)


@app.command()
def info():
    """Show index information."""
    try:
        builder = IndexBuilder()
        collections = builder.list_collections()

        table = Table(show_header=True, header_style="bold magenta")
        table.add_column("Setting", style="cyan")
        table.add_column("Value", style="green")

        table.add_row("App Name", settings.app_name)
        table.add_row("Version", settings.app_version)
        table.add_row("Collection Name", settings.collection_name)
        table.add_row("Vector Store Path", str(settings.vector_store_path))
        table.add_row("Model", settings.openai_model)
        table.add_row("Embedding Model", settings.openai_embedding_model)
        table.add_row("Collections Found", ", ".join(collections) if collections else "None")
        table.add_row(
            "Index Status",
            "Ready" if settings.collection_name in collections else "Not Initialized",
        )

        console.print(table)

    except Exception as e:
        console.print(f"[bold red]Error: {e}[/bold red]")
        raise typer.Exit(1)


@app.command()
def delete():
    """Delete the current index."""
    confirm = typer.confirm("Are you sure you want to delete the index?")

    if not confirm:
        console.print("[yellow]Cancelled[/yellow]")
        return

    try:
        builder = IndexBuilder()
        builder.delete_collection()
        console.print(f"[bold green]Index '{settings.collection_name}' deleted successfully[/bold green]")

    except Exception as e:
        console.print(f"[bold red]Error: {e}[/bold red]")
        raise typer.Exit(1)


if __name__ == "__main__":
    app()
