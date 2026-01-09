# Quick Start Guide - Mini-RAG System

## 1. Setup (5 minutes)

### Install Dependencies
```bash
pip install -r requirements.txt
```

**Note**: This will install:
- `sentence-transformers` (for embeddings)
- `transformers` (for tokenization)
- `faiss-cpu` (for vector search)
- `openai` (for GPT API)
- `numpy` and `python-dotenv`

### Set Up OpenAI API Key

**Option 1: Environment Variable (Recommended)**
```bash
# Windows PowerShell
$env:OPENAI_API_KEY="sk-your-key-here"

# Linux/Mac
export OPENAI_API_KEY="sk-your-key-here"
```

**Option 2: .env File**
Create a `.env` file in the project directory:
```
OPENAI_API_KEY=sk-your-key-here
```

Get your API key from: https://platform.openai.com/api-keys

## 2. Quick Test (2 minutes)

### Test 1: Interactive Mode
```bash
python mini_rag.py
```

The system will:
1. Load documents from `documents/` folder
2. Build the FAISS index (takes ~10-30 seconds)
3. Start interactive query mode

**Try these questions:**
- "How many sick days do employees get per year?"
- "What is the company's refund policy?"
- "What are the types of machine learning?"

Type `quit` to exit.

### Test 2: Run Test Suite
```bash
python test_rag.py
```

This runs 5 predefined questions and generates test results.

## 3. Customize Configuration

### Different Chunking Modes
```bash
# Fixed-size (fast, default)
python mini_rag.py --chunking-mode fixed

# Header-aware (better for structured docs)
python mini_rag.py --chunking-mode header-aware

# Semantic (most accurate, slower)
python mini_rag.py --chunking-mode semantic
```

### Enable Reranking (Stretch Goal)
```bash
python mini_rag.py --reranking
```

### Combine Options
```bash
python mini_rag.py --chunking-mode header-aware --reranking --top-k 10
```

## 4. Expected Behavior

### First Run (Building Index)
```
Building Mini-RAG System
============================================================
Loaded 3 documents from documents
Chunking documents using 'fixed' mode...
Created 47 chunks from 3 documents
Average chunk size: 385 tokens
Building FAISS index for 47 chunks...
Index built successfully. Dimension: 384, Size: 47
```

### Query Example
```
Query: How many sick days do employees get per year?
------------------------------------------------------------

Retrieved 5 chunks:
  1. [employee_handbook.txt] Score: 0.2341 - Employees are entitled to 10 paid sick days...
  2. [employee_handbook.txt] Score: 0.2567 - Sick leave can be taken in increments...

Generating answer with LLM...

Answer:
According to [Document: employee_handbook.txt, Chunk 3], employees are entitled to 10 paid sick days per year...
```

## 5. Troubleshooting

### "Module not found" error
→ Run: `pip install -r requirements.txt`

### "OPENAI_API_KEY not found"
→ Set the environment variable or create `.env` file

### Slow performance
→ Use `--chunking-mode fixed` (fastest option)

### Poor answer quality
→ Try `--chunking-mode semantic --reranking`

### No documents found
→ Ensure `documents/` folder contains `.txt` files

## 6. File Structure

```
RAG Basics/
├── documents/              # Your text files here
│   ├── employee_handbook.txt
│   ├── faq.txt
│   └── tech_blog.txt
├── mini_rag.py            # Main implementation
├── test_rag.py            # Test script
├── requirements.txt       # Dependencies
├── README.md             # Full documentation
├── EXPLANATION.md        # Detailed explanation for video
└── QUICK_START.md        # This file
```

## 7. Next Steps

1. ✅ Test with sample questions
2. ✅ Try different chunking modes
3. ✅ Test reranking feature
4. ✅ Read `EXPLANATION.md` for video guide
5. ✅ Customize with your own documents

## Common Commands Reference

```bash
# Basic usage
python mini_rag.py

# With header-aware chunking
python mini_rag.py --chunking-mode header-aware

# With reranking
python mini_rag.py --reranking

# With semantic chunking and reranking
python mini_rag.py --chunking-mode semantic --reranking

# Run tests
python test_rag.py

# Get help
python mini_rag.py --help
```

---

**Ready to go!** Start with `python mini_rag.py` and try asking some questions.

