# LlamaIndex RAG for Papers

A Retrieval-Augmented Generation (RAG) system for academic paper retrieval and question answering, built with LlamaIndex and FastAPI.

## Features

- **Document Processing**: Automatically processes PDF, DOCX, and TXT files
- **Vector Search**: Uses embeddings for semantic search across papers
- **Question Answering**: Natural language Q&A with source citations
- **REST API**: FastAPI-based API for easy integration
- **CLI Tools**: Command-line interface for indexing and querying
- **Persistent Storage**: ChromaDB for vector storage

## Architecture

```
LlamaIndexRagForPaper/
├── src/
│   ├── core/              # Core RAG functionality
│   │   ├── document_loader.py    # Document loading and parsing
│   │   ├── index_builder.py      # Vector index management
│   │   └── query_engine.py       # Query processing
│   ├── api/               # FastAPI routes and models
│   │   ├── routes.py
│   │   └── models.py
│   ├── utils/             # Utilities
│   ├── app.py             # FastAPI application
│   ├── main.py            # CLI entry point
│   └── config.py          # Configuration management
├── data/
│   └── papers/            # Upload your papers here
├── storage/
│   ├── index/             # Index storage
│   └── vector_store/      # Vector database
├── tests/                 # Unit tests
└── examples/              # Example scripts
```

## Installation

### Prerequisites

- Python 3.9 or higher
- OpenAI API key (for embeddings and LLM)

### Setup

1. Clone the repository:
```bash
git clone https://github.com/yourusername/LlamaIndexRagForPaper.git
cd LlamaIndexRagForPaper
```

2. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Configure environment variables:
```bash
cp .env.example .env
# Edit .env and add your OpenAI API key
```

## Configuration

Edit `.env` to configure the system:

```env
# Required
OPENAI_API_KEY=your_api_key_here

# Optional
OPENAI_MODEL=gpt-4-turbo-preview
OPENAI_EMBEDDING_MODEL=text-embedding-3-small
CHUNK_SIZE=1024
CHUNK_OVERLAP=200
```

## Usage

### CLI Commands

#### 1. Index Papers

Index all papers in a directory:

```bash
python -m src.main index ./data/papers
```

Rebuild index from scratch:

```bash
python -m src.main index ./data/papers --rebuild
```

#### 2. Query Papers

Ask questions about indexed papers:

```bash
python -m src.main query "What are the main findings?"
```

Adjust number of retrieved sources:

```bash
python -m src.main query "What are the main findings?" --top-k 10
```

#### 3. View Index Info

```bash
python -m src.main info
```

#### 4. Delete Index

```bash
python -m src.main delete
```

### API Server

Start the API server:

```bash
python -m src.main serve
```

The API will be available at `http://localhost:8000`

API documentation (Swagger UI): `http://localhost:8000/docs`

### API Endpoints

#### Health Check
```bash
curl http://localhost:8000/api/v1/health
```

#### Upload Papers
```bash
curl -X POST "http://localhost:8000/api/v1/upload" \
  -F "files=@paper1.pdf" \
  -F "files=@paper2.pdf"
```

#### Query Papers
```bash
curl -X POST "http://localhost:8000/api/v1/query" \
  -H "Content-Type: application/json" \
  -d '{"question": "What are the main findings?", "top_k": 5}'
```

#### Get Index Stats
```bash
curl http://localhost:8000/api/v1/index/stats
```

#### Delete Index
```bash
curl -X DELETE http://localhost:8000/api/v1/index
```

## Python API

You can also use the system programmatically:

```python
from src.core.document_loader import DocumentLoader
from src.core.index_builder import IndexBuilder
from src.core.query_engine import QueryEngine

# Load documents
loader = DocumentLoader()
documents = loader.load_documents("./data/papers")

# Build index
builder = IndexBuilder()
index = builder.build_index_from_documents(documents)

# Query
engine = QueryEngine(index)
result = engine.query("What are the main findings?")

print(result["answer"])
for source in result["sources"]:
    print(f"Score: {source['score']:.4f}")
    print(f"Text: {source['text'][:200]}...")
```

## Development

### Install Development Dependencies

```bash
pip install -e ".[dev]"
```

### Run Tests

```bash
pytest
```

### Code Formatting

```bash
black src/
ruff check src/
```

## Supported File Formats

- PDF (`.pdf`)
- Microsoft Word (`.docx`)
- Text files (`.txt`, `.md`)

## Configuration Options

| Option | Description | Default |
|--------|-------------|---------|
| `OPENAI_API_KEY` | OpenAI API key | Required |
| `OPENAI_MODEL` | LLM model name | `gpt-4-turbo-preview` |
| `OPENAI_EMBEDDING_MODEL` | Embedding model | `text-embedding-3-small` |
| `CHUNK_SIZE` | Document chunk size | `1024` |
| `CHUNK_OVERLAP` | Chunk overlap | `200` |
| `VECTOR_STORE_TYPE` | Vector store type | `chroma` |
| `COLLECTION_NAME` | Collection name | `paper_collection` |
| `API_HOST` | API host | `0.0.0.0` |
| `API_PORT` | API port | `8000` |

## Troubleshooting

### "No module named 'src'"

Make sure you're running commands from the project root directory.

### "No index found"

Index your documents first using `python -m src.main index ./data/papers`

### OpenAI API errors

- Verify your API key in `.env`
- Check your OpenAI account credits
- Ensure you have access to the specified models

## License

MIT License - see LICENSE file for details

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## Acknowledgments

- Built with [LlamaIndex](https://github.com/run-llama/llama_index)
- Vector storage by [ChromaDB](https://www.trychroma.com/)
- API framework: [FastAPI](https://fastapi.tiangolo.com/)
