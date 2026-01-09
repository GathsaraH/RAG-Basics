# Mini-RAG System - Explanation Document

## What is This Project?

This is a **Retrieval-Augmented Generation (RAG) system** - a complete implementation that demonstrates how to build an AI system that can answer questions by searching through documents and using a Large Language Model (LLM) to generate answers.

## What is RAG?

**Retrieval-Augmented Generation** combines two powerful techniques:

1. **Information Retrieval**: Searches through documents to find relevant information
2. **LLM Generation**: Uses a language model (like GPT-3.5 or GPT-4) to generate natural language answers based on the retrieved information

Instead of asking the AI model to "know everything," RAG makes it look up information from a knowledge base first, then generate an answer. This approach:
- Reduces hallucinations (made-up information)
- Keeps answers grounded in actual documents
- Allows easy updates by adding new documents
- Provides citations showing where information came from

## How This System Works

### 1. **Document Loading** (`DocumentLoader`)
- Loads text files from the `documents/` folder
- Currently includes 3 sample documents:
  - `employee_handbook.txt` - Company policies and procedures
  - `faq.txt` - Frequently asked questions
  - `tech_blog.txt` - Technical blog articles

### 2. **Chunking** (`Chunker`)
Documents are split into smaller pieces called "chunks" (~300-500 tokens each). This is necessary because:
- Embedding models have token limits
- Smaller chunks improve search precision
- Allows retrieving specific relevant sections

**Three Chunking Strategies Available:**

- **Fixed-size Chunking**: Splits text into equal-sized chunks (fast, but may split mid-sentence)
- **Header-aware Chunking**: Respects section headers for coherence (better context preservation)
- **Semantic Chunking**: Splits at sentence boundaries where topics shift (most accurate, slower)

### 3. **Embedding Generation** (`VectorStore`)
- Each chunk is converted into a vector (numerical representation) using the `all-MiniLM-L6-v2` model
- These embeddings capture the semantic meaning of the text
- Similar texts have similar vectors, enabling semantic search

### 4. **Vector Database (FAISS)**
- All chunk embeddings are stored in a FAISS (Facebook AI Similarity Search) index
- FAISS enables fast similarity search to find relevant chunks
- When you ask a question, the system:
  1. Converts your question into an embedding
  2. Searches the FAISS index for the most similar chunks
  3. Returns the top-k most relevant chunks

### 5. **Retrieval & Reranking (Optional)**
- Retrieves top-k chunks based on similarity
- **Optional Reranking**: Uses a cross-encoder model (`ms-marco-MiniLM-L-6-v2`) to reorder results
  - First retrieval: Fast but uses only query-embedding similarity
  - Reranking: Slower but more accurate, considers query-chunk pairs together

### 6. **Answer Generation** (`LLMGenerator`)
- Takes the user's question and retrieved chunks
- Builds a prompt that includes the context documents
- Sends to OpenAI's GPT model (GPT-3.5-turbo or GPT-4)
- The model generates an answer based ONLY on the provided context
- Includes citations showing which document and chunk the information came from

## Components Breakdown

### Main Classes:

1. **`DocumentLoader`**: Loads .txt files from a directory
2. **`Chunker`**: Splits documents into chunks with different strategies
3. **`VectorStore`**: Generates embeddings and manages FAISS index
4. **`Reranker`**: (Optional) Reorders retrieval results for better precision
5. **`LLMGenerator`**: Generates answers using OpenAI's API
6. **`MiniRAG`**: Main class that combines all components

## What to Expect When Running

### Initial Setup:
1. The system loads 3 text files (handbook, FAQ, blog)
2. Documents are split into chunks (you'll see how many chunks were created)
3. Embeddings are generated for each chunk (progress bar will show)
4. FAISS index is built (takes a few seconds depending on document size)

### When Asking Questions:

**Example Question**: "How many sick days do employees get per year?"

**Expected Behavior:**
1. System shows the question
2. Searches for relevant chunks
3. Displays retrieved chunks with their filenames and similarity scores
4. Generates an answer using GPT
5. Returns an answer with citations

**Example Output:**
```
Query: How many sick days do employees get per year?
------------------------------------------------------------

Retrieved 5 chunks:
  1. [employee_handbook.txt] Score: 0.2341 - Employees are entitled to 10 paid sick days per year...
  2. [employee_handbook.txt] Score: 0.2567 - Sick leave can be taken in increments...
  ...

Generating answer with LLM...

Answer:
According to [Document: employee_handbook.txt, Chunk 3], employees are entitled to 10 paid sick days per year. Sick leave can be taken in increments of half-days or full days, and medical certificates are required for absences exceeding 3 consecutive days.
```

## Testing with 5 Questions

The `test_rag.py` script tests the system with 5 predefined questions covering:
1. FAQ questions (refund policy)
2. Employee handbook (sick days, work hours)
3. Technical blog content (machine learning types)

**What the Test Shows:**
- ✓ Whether the system found the correct source document
- ✓ Quality of generated answers
- ✓ Which chunking strategies work best
- ✓ Impact of reranking on results

**Test Results Include:**
- Success rate (how many questions were answered correctly)
- Source matching (did it find the right document?)
- Answer quality (length, relevance, citations)

## Configuration Options

### Chunking Modes:
```bash
# Fixed-size chunking (default, fastest)
python mini_rag.py --chunking-mode fixed

# Header-aware chunking (better for structured documents)
python mini_rag.py --chunking-mode header-aware

# Semantic chunking (most accurate, slower)
python mini_rag.py --chunking-mode semantic
```

### Reranking (Stretch Goal):
```bash
# Enable reranking for better precision
python mini_rag.py --reranking
```

### Top-K Results:
```bash
# Retrieve top 10 chunks instead of default 5
python mini_rag.py --top-k 10
```

## Strengths of This Implementation

✓ **Complete RAG Pipeline**: Covers all core components (ingestion, chunking, retrieval, generation)
✓ **Multiple Chunking Strategies**: Three different modes for different use cases
✓ **FAISS Vector Store**: Fast and efficient similarity search
✓ **Optional Reranking**: Stretch goal implementation for improved precision
✓ **Citations**: Answers include document sources for transparency
✓ **Error Handling**: Handles missing API keys and other errors gracefully
✓ **Test Suite**: Includes 5 test questions with evaluation

## Known Limitations & Where It Might Fail

1. **API Key Required**: Needs OpenAI API key (costs apply for GPT queries)
   - **Fix**: Set `OPENAI_API_KEY` environment variable

2. **Context Window**: May struggle with very long questions or when all chunks together exceed token limits
   - **Mitigation**: System retrieves top-k chunks (default 5) to stay within limits

3. **Hallucination**: If no relevant chunks are found, LLM might still generate an answer
   - **Mitigation**: Prompt instructs model to say "I don't know" when information is missing

4. **Chunking Quality**: Fixed-size chunking may split important information across chunks
   - **Mitigation**: Header-aware or semantic chunking preserve better context

5. **Retrieval Misses**: Sometimes the most relevant chunk might not be in top-k results
   - **Mitigation**: Reranking improves precision, can increase top-k

6. **Document Format**: Currently only supports .txt files
   - **Enhancement**: Could extend to PDF, DOCX, etc.

## Performance Notes

- **Building Index**: Takes ~10-30 seconds depending on document size
- **Query Processing**: Takes ~3-5 seconds per question (with API call)
- **Reranking**: Adds ~1-2 seconds but improves result quality
- **Embedding Model**: Uses CPU by default (GPU optional for faster processing)

## Next Steps / Enhancements

1. Add support for PDF and DOCX files
2. Implement hybrid search (combine dense embeddings + keyword search)
3. Add query expansion (generate paraphrases for better recall)
4. Implement guardrails (confidence scores, refusal for low-confidence queries)
5. Add evaluation metrics (Hit@k, nDCG, ROUGE scores)
6. Support for other LLM providers (Anthropic Claude, local models)
7. Web interface for easier interaction

## For Your Explanation Video

**Key Points to Cover:**

1. **What is RAG?** (Retrieval-Augmented Generation concept)
2. **Why use RAG?** (Reduces hallucinations, allows dynamic knowledge)
3. **Pipeline Walkthrough**: Show how documents → chunks → embeddings → FAISS → retrieval → LLM → answer
4. **Live Demo**: Run a few questions showing the system working
5. **Chunking Comparison**: Show how different chunking modes affect results
6. **Reranking Demo**: Show the improvement with reranking enabled
7. **Test Results**: Show the 5-question test and success rate
8. **Where It Works Well**: FAQ questions, policy queries, technical content
9. **Where It Fails**: Very specific details, ambiguous questions, information not in documents

**Demo Questions to Try:**
- "What is the refund policy?" → Works well (clear FAQ answer)
- "How many vacation days do employees get?" → Works well (handbook)
- "Explain neural networks" → Works well (blog content)
- "What is the weather today?" → Fails (not in documents)
- Very complex multi-part questions → Might work, depends on chunking

---

**This implementation fulfills all coursework requirements:**
- ✓ Loads 2-3 text files
- ✓ Splits into chunks (~300-500 tokens)
- ✓ Generates embeddings & stores in FAISS
- ✓ Retrieves + answers with LLM
- ✓ Tests with 5 questions
- ✓ Stretch goal: Toggle for reranking and chunking modes

