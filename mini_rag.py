"""
Mini-RAG System Implementation
This script implements a Retrieval-Augmented Generation (RAG) system with:
- Document loading from text files
- Multiple chunking strategies (fixed-size, header-aware, semantic)
- Embedding generation and FAISS vector store
- Retrieval and LLM-based answer generation
- Optional reranking functionality
"""

import os
import json
from typing import List, Dict, Tuple, Optional
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer, CrossEncoder
from transformers import AutoTokenizer
import faiss
import openai
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Configuration
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
CHUNK_SIZE = 400  # Tokens per chunk (300-500 range)
CHUNK_OVERLAP = 50  # Overlap between chunks
LLM_MODEL = "gpt-3.5-turbo"  # or "gpt-4" for better results


class DocumentLoader:
    """Loads text files from a directory."""
    
    def __init__(self, documents_dir: str):
        self.documents_dir = Path(documents_dir)
    
    def load_documents(self) -> List[Dict[str, str]]:
        """Load all .txt files from the documents directory."""
        documents = []
        
        for file_path in self.documents_dir.glob("*.txt"):
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
                documents.append({
                    'filename': file_path.name,
                    'content': content
                })
        
        print(f"Loaded {len(documents)} documents from {self.documents_dir}")
        return documents


class Chunker:
    """Handles document chunking with multiple strategies."""
    
    def __init__(self, chunk_size: int = CHUNK_SIZE, chunk_overlap: int = CHUNK_OVERLAP):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.tokenizer = AutoTokenizer.from_pretrained("gpt2")
    
    def count_tokens(self, text: str) -> int:
        """Count tokens in text."""
        return len(self.tokenizer.encode(text))
    
    def fixed_size_chunking(self, text: str) -> List[str]:
        """
        Fixed-size chunking - splits text into equal-sized chunks.
        May split mid-sentence but is fast and deterministic.
        """
        tokens = self.tokenizer.encode(text)
        chunks = []
        
        for i in range(0, len(tokens), self.chunk_size - self.chunk_overlap):
            chunk_tokens = tokens[i:i + self.chunk_size]
            chunk_text = self.tokenizer.decode(chunk_tokens, skip_special_tokens=True)
            if chunk_text.strip():
                chunks.append(chunk_text.strip())
        
        return chunks
    
    def header_aware_chunking(self, text: str) -> List[str]:
        """
        Header-aware chunking - respects section headers for coherence.
        Splits at headers (lines starting with numbers or all caps) before applying fixed-size.
        """
        lines = text.split('\n')
        sections = []
        current_section = []
        
        for line in lines:
            # Check if line is a header (numbered, all caps, or specific patterns)
            is_header = (
                line.strip() and (
                    line.strip()[0].isdigit() and len(line.strip()) < 100
                    or line.isupper() and len(line) > 5 and len(line) < 100
                    or line.strip().startswith(('Q:', 'Article', 'Chapter', 'Section'))
                )
            )
            
            if is_header and current_section:
                sections.append('\n'.join(current_section))
                current_section = [line]
            else:
                current_section.append(line)
        
        if current_section:
            sections.append('\n'.join(current_section))
        
        # Now apply fixed-size chunking to each section
        all_chunks = []
        for section in sections:
            section_chunks = self.fixed_size_chunking(section)
            all_chunks.extend(section_chunks)
        
        return all_chunks
    
    def semantic_chunking(self, text: str, sentences_per_chunk: int = 10) -> List[str]:
        """
        Semantic chunking - splits at sentence boundaries.
        More accurate but slower than fixed-size.
        """
        sentences = text.replace('\n', ' ').split('.')
        sentences = [s.strip() + '.' for s in sentences if s.strip()]
        
        chunks = []
        current_chunk = []
        current_size = 0
        
        for sentence in sentences:
            sent_tokens = self.count_tokens(sentence)
            
            if current_size + sent_tokens > self.chunk_size and current_chunk:
                chunks.append(' '.join(current_chunk))
                # Keep last few sentences for overlap
                overlap_sentences = current_chunk[-min(3, len(current_chunk)):]
                current_chunk = overlap_sentences + [sentence]
                current_size = sum(self.count_tokens(s) for s in current_chunk)
            else:
                current_chunk.append(sentence)
                current_size += sent_tokens
        
        if current_chunk:
            chunks.append(' '.join(current_chunk))
        
        return chunks
    
    def chunk_document(self, document: Dict[str, str], mode: str = "fixed") -> List[Dict[str, str]]:
        """
        Chunk a document based on the specified mode.
        
        Args:
            document: Document dictionary with 'filename' and 'content'
            mode: Chunking mode - "fixed", "header-aware", or "semantic"
        
        Returns:
            List of chunk dictionaries with metadata
        """
        text = document['content']
        filename = document['filename']
        
        if mode == "fixed":
            chunks_text = self.fixed_size_chunking(text)
        elif mode == "header-aware":
            chunks_text = self.header_aware_chunking(text)
        elif mode == "semantic":
            chunks_text = self.semantic_chunking(text)
        else:
            raise ValueError(f"Unknown chunking mode: {mode}")
        
        # Add metadata to chunks
        chunked_documents = []
        for i, chunk_text in enumerate(chunks_text):
            chunked_documents.append({
                'filename': filename,
                'chunk_id': i,
                'content': chunk_text,
                'chunking_mode': mode
            })
        
        return chunked_documents


class VectorStore:
    """Manages embeddings and FAISS vector store."""
    
    def __init__(self, embedding_model: str = EMBEDDING_MODEL):
        self.embedding_model = SentenceTransformer(embedding_model)
        self.dimension = self.embedding_model.get_sentence_embedding_dimension()
        self.index = None
        self.chunks_metadata = []
    
    def generate_embeddings(self, texts: List[str]) -> np.ndarray:
        """Generate embeddings for a list of texts."""
        embeddings = self.embedding_model.encode(texts, show_progress_bar=True)
        return np.array(embeddings, dtype='float32')
    
    def build_index(self, chunks: List[Dict[str, str]]):
        """Build FAISS index from chunks."""
        print(f"Building FAISS index for {len(chunks)} chunks...")
        
        # Extract texts and metadata
        texts = [chunk['content'] for chunk in chunks]
        self.chunks_metadata = chunks
        
        # Generate embeddings
        embeddings = self.generate_embeddings(texts)
        
        # Create FAISS index (using L2 distance)
        self.index = faiss.IndexFlatL2(self.dimension)
        self.index.add(embeddings)
        
        print(f"Index built successfully. Dimension: {self.dimension}, Size: {self.index.ntotal}")
    
    def search(self, query: str, k: int = 5) -> List[Tuple[Dict[str, str], float]]:
        """
        Search for top-k most similar chunks.
        
        Returns:
            List of (chunk_metadata, distance_score) tuples
        """
        if self.index is None:
            raise ValueError("Index not built. Call build_index() first.")
        
        # Generate query embedding
        query_embedding = self.embedding_model.encode([query])
        query_vector = np.array(query_embedding, dtype='float32')
        
        # Search
        distances, indices = self.index.search(query_vector, min(k, self.index.ntotal))
        
        # Retrieve chunks with metadata
        results = []
        for i, (idx, dist) in enumerate(zip(indices[0], distances[0])):
            if idx < len(self.chunks_metadata):
                results.append((self.chunks_metadata[idx], float(dist)))
        
        return results


class Reranker:
    """Reranks retrieval results using a cross-encoder model."""
    
    def __init__(self, model_name: str = RERANKER_MODEL):
        print(f"Loading reranker model: {model_name}")
        self.reranker = CrossEncoder(model_name)
    
    def rerank(self, query: str, chunks: List[Tuple[Dict[str, str], float]], top_k: int = 5) -> List[Tuple[Dict[str, str], float]]:
        """
        Rerank chunks based on query-chunk relevance.
        
        Args:
            query: User query
            chunks: List of (chunk_metadata, original_score) tuples
            top_k: Number of top results to return
        
        Returns:
            Reranked list of (chunk_metadata, rerank_score) tuples
        """
        if not chunks:
            return []
        
        # Prepare pairs for cross-encoder
        pairs = [(query, chunk[0]['content']) for chunk in chunks]
        
        # Get rerank scores
        rerank_scores = self.reranker.predict(pairs)
        
        # Combine with original chunks and sort
        reranked = [(chunks[i][0], float(score)) for i, score in enumerate(rerank_scores)]
        reranked.sort(key=lambda x: x[1], reverse=True)  # Higher score = better match
        
        return reranked[:top_k]


class LLMGenerator:
    """Generates answers using LLM with retrieved context."""
    
    def __init__(self, model: str = LLM_MODEL):
        self.model = model
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            print("Warning: OPENAI_API_KEY not found in environment variables.")
            self.client = None
        else:
            try:
                # Try modern OpenAI client (v1.0+)
                self.client = openai.OpenAI(api_key=api_key)
            except AttributeError:
                # Fallback to legacy API (v0.x)
                openai.api_key = api_key
                self.client = "legacy"
    
    def generate_answer(self, query: str, retrieved_chunks: List[Dict[str, str]]) -> str:
        """
        Generate answer using LLM with retrieved context.
        
        Args:
            query: User query
            retrieved_chunks: List of retrieved chunk dictionaries
        
        Returns:
            Generated answer string
        """
        if not self.client:
            return "Error: OpenAI API key not configured. Please set OPENAI_API_KEY environment variable."
        
        # Build context from retrieved chunks
        context_parts = []
        for i, chunk in enumerate(retrieved_chunks, 1):
            context_parts.append(
                f"[Document: {chunk['filename']}, Chunk {chunk.get('chunk_id', i)}]\n{chunk['content']}"
            )
        
        context = "\n\n---\n\n".join(context_parts)
        
        # Create prompt
        prompt = f"""You are a helpful assistant that answers questions based on the provided context documents.

Context Documents:
{context}

Question: {query}

Instructions:
- Answer the question based ONLY on the information in the context documents above.
- If the answer is not in the context, say "I don't have enough information in the provided documents to answer this question."
- Cite which document and chunk the information comes from (e.g., "According to [Document: filename.txt, Chunk 3]...").
- Be concise but complete.
- If there are multiple relevant pieces of information, synthesize them clearly.

Answer:"""
        
        messages = [
            {"role": "system", "content": "You are a helpful assistant that answers questions based on provided context documents."},
            {"role": "user", "content": prompt}
        ]
        
        try:
            # Try modern OpenAI client (v1.0+)
            if self.client != "legacy":
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=0.1,  # Low temperature for more factual answers
                    max_tokens=500
                )
                return response.choices[0].message.content.strip()
            else:
                # Fallback to legacy API (v0.x)
                response = openai.ChatCompletion.create(
                    model=self.model,
                    messages=messages,
                    temperature=0.1,
                    max_tokens=500
                )
                return response.choices[0].message.content.strip()
        
        except Exception as e:
            return f"Error generating answer: {str(e)}"


class MiniRAG:
    """Main RAG system that combines all components."""
    
    def __init__(
        self,
        documents_dir: str = "documents",
        chunking_mode: str = "fixed",
        use_reranking: bool = False,
        top_k: int = 5
    ):
        self.chunking_mode = chunking_mode
        self.use_reranking = use_reranking
        self.top_k = top_k
        
        # Initialize components
        self.loader = DocumentLoader(documents_dir)
        self.chunker = Chunker()
        self.vector_store = VectorStore()
        self.llm_generator = LLMGenerator()
        self.reranker = Reranker() if use_reranking else None
        
        # State
        self.documents = []
        self.chunks = []
        self.is_built = False
    
    def build(self):
        """Build the RAG system by loading documents, chunking, and indexing."""
        print("=" * 60)
        print("Building Mini-RAG System")
        print("=" * 60)
        
        # Load documents
        self.documents = self.loader.load_documents()
        
        # Chunk documents
        print(f"\nChunking documents using '{self.chunking_mode}' mode...")
        self.chunks = []
        for doc in self.documents:
            doc_chunks = self.chunker.chunk_document(doc, mode=self.chunking_mode)
            self.chunks.extend(doc_chunks)
        
        print(f"Created {len(self.chunks)} chunks from {len(self.documents)} documents")
        print(f"Average chunk size: {np.mean([self.chunker.count_tokens(c['content']) for c in self.chunks]):.0f} tokens")
        
        # Build vector store
        self.vector_store.build_index(self.chunks)
        self.is_built = True
        
        print("\n✓ RAG system built successfully!")
        print(f"  - Documents: {len(self.documents)}")
        print(f"  - Chunks: {len(self.chunks)}")
        print(f"  - Chunking mode: {self.chunking_mode}")
        print(f"  - Reranking: {'Enabled' if self.use_reranking else 'Disabled'}")
        print("=" * 60)
    
    def query(self, question: str) -> Dict[str, any]:
        """
        Query the RAG system.
        
        Args:
            question: User question
        
        Returns:
            Dictionary with answer, retrieved chunks, and metadata
        """
        if not self.is_built:
            raise ValueError("RAG system not built. Call build() first.")
        
        print(f"\nQuery: {question}")
        print("-" * 60)
        
        # Retrieve relevant chunks
        retrieved = self.vector_store.search(question, k=self.top_k * 2 if self.use_reranking else self.top_k)
        
        # Rerank if enabled
        if self.use_reranking and self.reranker:
            print("Reranking results...")
            retrieved = self.reranker.rerank(question, retrieved, top_k=self.top_k)
        
        # Take top-k
        top_chunks = retrieved[:self.top_k]
        
        print(f"\nRetrieved {len(top_chunks)} chunks:")
        for i, (chunk, score) in enumerate(top_chunks, 1):
            chunk_preview = chunk['content'][:100].replace('\n', ' ')
            print(f"  {i}. [{chunk['filename']}] Score: {score:.4f} - {chunk_preview}...")
        
        # Generate answer
        print("\nGenerating answer with LLM...")
        answer = self.llm_generator.generate_answer(question, [chunk for chunk, _ in top_chunks])
        
        return {
            'question': question,
            'answer': answer,
            'retrieved_chunks': top_chunks,
            'num_chunks': len(top_chunks),
            'chunking_mode': self.chunking_mode,
            'reranking_used': self.use_reranking
        }


def main():
    """Main function for interactive usage."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Mini-RAG System")
    parser.add_argument("--documents-dir", default="documents", help="Directory containing text files")
    parser.add_argument("--chunking-mode", choices=["fixed", "header-aware", "semantic"], 
                       default="fixed", help="Chunking strategy")
    parser.add_argument("--reranking", action="store_true", help="Enable reranking")
    parser.add_argument("--top-k", type=int, default=5, help="Number of chunks to retrieve")
    
    args = parser.parse_args()
    
    # Build RAG system
    rag = MiniRAG(
        documents_dir=args.documents_dir,
        chunking_mode=args.chunking_mode,
        use_reranking=args.reranking,
        top_k=args.top_k
    )
    rag.build()
    
    # Interactive query loop
    print("\n" + "=" * 60)
    print("RAG System Ready! Enter questions (or 'quit' to exit)")
    print("=" * 60)
    
    while True:
        question = input("\nQuestion: ").strip()
        if question.lower() in ['quit', 'exit', 'q']:
            break
        
        if not question:
            continue
        
        try:
            result = rag.query(question)
            print(f"\nAnswer:\n{result['answer']}\n")
        except Exception as e:
            print(f"Error: {e}")


if __name__ == "__main__":
    main()

