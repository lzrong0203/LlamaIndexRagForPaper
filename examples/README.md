# Examples

This directory contains example scripts demonstrating how to use the LlamaIndex RAG for Papers system.

## Available Examples

### 1. Basic Usage (`basic_usage.py`)

Demonstrates the fundamental workflow:
- Loading documents
- Building an index
- Querying the index
- Viewing results with sources

Run:
```bash
python examples/basic_usage.py
```

### 2. Advanced Usage (`advanced_usage.py`)

Shows advanced features:
- Custom chunk sizes and overlap
- Custom collection names
- Custom LLM parameters
- Different response modes
- Retrieving context without generating answers
- Updating query parameters dynamically
- Incremental indexing

Run:
```bash
python examples/advanced_usage.py
```

### 3. Async Usage (`async_usage.py`)

Demonstrates asynchronous querying:
- Processing multiple queries concurrently
- Using async/await patterns
- Performance optimization with parallel queries

Run:
```bash
python examples/async_usage.py
```

## Prerequisites

1. Install the package:
```bash
pip install -r requirements.txt
```

2. Set up your `.env` file with your OpenAI API key:
```bash
cp .env.example .env
# Edit .env and add your API key
```

3. Add some papers to `./data/papers/` or use the sample paper provided

## Sample Data

A sample academic paper is provided in `./data/papers/sample_paper.txt` for testing purposes.

## Notes

- All examples assume you have papers in the `./data/papers/` directory
- Make sure to run examples from the project root directory
- The first run will create an index, subsequent runs will reuse it unless you rebuild
