"""
FAISS Vector Database Module for RAG (Retrieval-Augmented Generation)
Loads variance.txt, creates embeddings, and performs similarity search
"""

import os
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from typing import List, Tuple
import pickle

# Configuration
VARIANCE_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "variance.txt")
FAISS_INDEX_PATH = os.path.join(os.path.dirname(__file__), "faiss_index.bin")
CHUNKS_PATH = os.path.join(os.path.dirname(__file__), "chunks.pkl")
EMBEDDING_MODEL = "all-MiniLM-L6-v2"  # Lightweight and fast embedding model

class VectorDB:
    def __init__(self):
        """Initialize the vector database"""
        self.model = SentenceTransformer(EMBEDDING_MODEL)
        self.index = None
        self.chunks = []
        self.chunk_size = 500
        self.chunk_overlap = 100
        
        # Load or create index
        if os.path.exists(FAISS_INDEX_PATH) and os.path.exists(CHUNKS_PATH):
            self._load_index()
        else:
            self._create_index()
    
    def _load_index(self):
        """Load existing FAISS index"""
        try:
            self.index = faiss.read_index(FAISS_INDEX_PATH)
            with open(CHUNKS_PATH, 'rb') as f:
                self.chunks = pickle.load(f)
            print(f"✓ Loaded FAISS index with {len(self.chunks)} chunks")
        except Exception as e:
            print(f"Error loading index: {e}. Creating new index...")
            self._create_index()
    
    def _read_variance_file(self) -> str:
        """Read variance.txt file"""
        if not os.path.exists(VARIANCE_FILE):
            raise FileNotFoundError(f"variance.txt not found at {VARIANCE_FILE}")
        
        with open(VARIANCE_FILE, 'r', encoding='utf-8') as f:
            return f.read()
    
    def _split_text_into_chunks(self, text: str) -> List[str]:
        """Split text into overlapping chunks"""
        chunks = []
        text_len = len(text)
        
        for i in range(0, text_len, self.chunk_size - self.chunk_overlap):
            chunk = text[i:i + self.chunk_size]
            if len(chunk.strip()) > 0:
                chunks.append(chunk)
        
        return chunks
    
    def _create_index(self):
        """Create FAISS index from variance.txt"""
        print("Creating FAISS index from variance.txt...")
        
        # Read and chunk text
        text = self._read_variance_file()
        self.chunks = self._split_text_into_chunks(text)
        
        # Create embeddings
        print(f"Creating embeddings for {len(self.chunks)} chunks...")
        embeddings = self.model.encode(self.chunks, convert_to_numpy=True)
        
        # Create FAISS index
        dimension = embeddings.shape[1]
        self.index = faiss.IndexFlatL2(dimension)
        self.index.add(embeddings.astype(np.float32))
        
        # Save index and chunks
        faiss.write_index(self.index, FAISS_INDEX_PATH)
        with open(CHUNKS_PATH, 'wb') as f:
            pickle.dump(self.chunks, f)
        
        print(f"✓ Created FAISS index with {len(self.chunks)} chunks")
    
    def similarity_search(self, query: str, k: int = 3) -> List[Tuple[str, float]]:
        """
        Search for similar chunks based on query
        
        Args:
            query: User's question or search query
            k: Number of results to return
        
        Returns:
            List of (chunk_text, similarity_score) tuples
        """
        if self.index is None:
            raise RuntimeError("FAISS index not initialized")
        
        # Encode query
        query_embedding = self.model.encode([query], convert_to_numpy=True).astype(np.float32)
        
        # Search
        distances, indices = self.index.search(query_embedding, min(k, len(self.chunks)))
        
        # Return results with chunks and similarity scores
        results = []
        for i, idx in enumerate(indices[0]):
            score = 1 / (1 + distances[0][i])  # Convert distance to similarity score
            results.append((self.chunks[idx], score))
        
        return results
    
    def get_context(self, query: str, k: int = 3) -> str:
        """
        Get context from similar chunks as a single string
        
        Args:
            query: User's question
            k: Number of chunks to retrieve
        
        Returns:
            Combined context string
        """
        results = self.similarity_search(query, k)
        context = "\n---\n".join([chunk for chunk, _ in results])
        return context


# Global vector DB instance
vector_db: VectorDB = None

def initialize_vector_db():
    """Initialize the global vector database"""
    global vector_db
    if vector_db is None:
        vector_db = VectorDB()
        print("Vector DB initialized!")

def get_vector_db() -> VectorDB:
    """Get the global vector database instance"""
    global vector_db
    if vector_db is None:
        initialize_vector_db()
    return vector_db
