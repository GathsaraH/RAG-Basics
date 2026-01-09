# Mini-RAG System - Coursework Project

A complete Retrieval-Augmented Generation (RAG) system implementation for AI Engineering coursework.

## Overview

This project implements a mini-RAG system that can answer questions by searching through documents and generating answers using a Large Language Model. It includes:

- Document loading from text files
- Multiple chunking strategies (fixed-size, header-aware, semantic)
- Embedding generation using sentence transformers
- FAISS vector store for fast similarity search
- Optional reranking for improved precision
- LLM-based answer generation with citations
- Test suite with 5 evaluation questions

## Requirements

- Python 3.8+
- OpenAI API key (for GPT-3.5/GPT-4)

## Installation

1. **Install dependencies:**
```bash
pip install -r requirements.txt
```

2. **Set up OpenAI API key:**
   
   Create a `.env` file in the project directory:
```
OPENAI_API_KEY=your_api_key_here
```

   Or set as environment variable:
```bash
# Windows PowerShell
$env:OPENAI_API_KEY="your_api_key_here"

# Linux/Mac
export OPENAI_API_KEY="your_api_key_here"
```

## Quick Start

### 1. Interactive Mode

Run the RAG system interactively:

```bash
python mini_rag.py
```

Default configuration:
- Chunking mode: `fixed`
- Reranking: `disabled`
- Top-k: `5`

**Custom Configuration:**

```bash
# Use header-aware chunking
python mini_rag.py --chunking-mode header-aware

# Enable reranking (stretch goal)
python mini_rag.py --reranking

# Combine options
python mini_rag.py --chunking-mode semantic --reranking --top-k 10
```

### 2. Run Tests

Test the system with 5 predefined questions:

```bash
python test_rag.py
```

This will test the system with:
- Fixed chunking (no reranking)
- Header-aware chunking (no reranking)
- Fixed chunking with reranking (stretch goal)

Results are saved to JSON files for analysis.

## Project Structure

```
RAG Basics/
├── documents/              # Sample text files
│   ├── employee_handbook.txt
│   ├── faq.txt
│   └── tech_blog.txt
├── mini_rag.py            # Main RAG implementation
├── test_rag.py            # Test script with 5 questions
├── requirements.txt       # Python dependencies
├── README.md             # This file
└── EXPLANATION.md        # Detailed explanation for video
```

## Usage Examples

### Example 1: Basic Query

```python
from mini_rag import MiniRAG

# Initialize and build
rag = MiniRAG(
    documents_dir="documents",
    chunking_mode="fixed",
    use_reranking=False,
    top_k=5
)
rag.build()

# Query
result = rag.query("How many sick days do employees get per year?")
print(result['answer'])
```

### Example 2: With Reranking

```python
rag = MiniRAG(
    documents_dir="documents",
    chunking_mode="header-aware",
    use_reranking=True,  # Enable reranking
    top_k=5
)
rag.build()

result = rag.query("What is the company's refund policy?")
print(result['answer'])
```

## Configuration Options

### Chunking Modes

- **`fixed`**: Fast, equal-sized chunks (may split mid-sentence)
- **`header-aware`**: Respects section headers for better coherence
- **`semantic`**: Splits at sentence boundaries (most accurate, slower)

### Reranking

- **`False`**: Standard similarity search (faster)
- **`True`**: Cross-encoder reranking (slower, better precision)

## Sample Documents

The project includes 3 sample documents:

1. **employee_handbook.txt**: Company policies, work schedules, leave policies
2. **faq.txt**: Frequently asked questions about products, support, billing
3. **tech_blog.txt**: Technical articles about ML, cloud computing, APIs, neural networks

## Expected Output

When running a query, you'll see:

```
Query: How many sick days do employees get per year?
------------------------------------------------------------

Retrieved 5 chunks:
  1. [employee_handbook.txt] Score: 0.2341 - Employees are entitled to 10 paid sick days...
  2. [employee_handbook.txt] Score: 0.2567 - Sick leave can be taken in increments...
  ...

Generating answer with LLM...

Answer:
According to [Document: employee_handbook.txt, Chunk 3], employees are entitled to 10 paid sick days per year. Sick leave can be taken in increments of half-days or full days...
```

## Testing

The test script evaluates the system with 5 questions covering:
- FAQ questions (refund policy, software updates)
- Employee handbook (sick days, work hours)
- Technical blog (machine learning types)

Run tests:
```bash
python test_rag.py
```

Test results are saved to JSON files showing:
- Success rate
- Source document matching
- Answer quality
- Performance metrics

## Troubleshooting

### Error: OpenAI API key not found
**Solution**: Set `OPENAI_API_KEY` environment variable or create `.env` file

### Error: Module not found
**Solution**: Install dependencies: `pip install -r requirements.txt`

### Slow performance
- Use `fixed` chunking mode (fastest)
- Disable reranking
- Reduce `top_k` value

### Poor answer quality
- Try `header-aware` or `semantic` chunking
- Enable reranking
- Increase `top_k` to retrieve more chunks

## Coursework Requirements Checklist

- ✓ Load 2-3 text files (handbook, FAQ, blog)
- ✓ Split into chunks (~300-500 tokens)
- ✓ Generate embeddings & store in FAISS
- ✓ Retrieve + answer with LLM
- ✓ Test with 5 questions → note where it works vs. fails
- ✓ Stretch goal: Toggle for reranking or chunking modes

## License

This project is for educational purposes as part of AI Engineering coursework.

## Additional Resources

- See `EXPLANATION.md` for detailed explanation and video guide
- FAISS documentation: https://github.com/facebookresearch/faiss
- Sentence Transformers: https://www.sbert.net/
- OpenAI API: https://platform.openai.com/docs

