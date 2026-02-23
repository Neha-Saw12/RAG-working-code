"""
Embedding Service Module
Handles text embedding generation using OpenAI API
"""
import os
import time
from typing import List, Dict, Any
import numpy as np

from django.conf import settings

from .logger import setup_logging, logger, log_performance, log_error

setup_logging()


class EmbeddingService:
    """Service for generating embeddings using OpenAI"""
    
    def __init__(self, model_name: str = "text-embedding-3-small", api_key: str = None):
        """
        Initialize embedding service
        
        Args:
            model_name: Name of embedding model
            api_key: OpenAI API key (if not provided, uses env var)
        """
        self.model_name = model_name
        self.vector_size = self._infer_vector_size(model_name)
        self.api_key = api_key or os.getenv('OPENAI_API_KEY') or settings.OPENAI_API_KEY
        
        if not self.api_key:
            raise ValueError("OPENAI_API_KEY not found in environment or settings")
        
        # Use OpenAI client directly with explicit http_client to avoid proxy issues
        import httpx
        http_client = httpx.Client()  # Create client without proxy configuration
        
        from openai import OpenAI
        self.client = OpenAI(api_key=self.api_key, http_client=http_client)
        self.model_name = model_name
        
        logger.info(f" EmbeddingService initialized with model: {model_name}")

    @staticmethod
    def _infer_vector_size(model_name: str) -> int:
        """Infer vector dimension from known OpenAI embedding models."""
        normalized = (model_name or "").strip().lower()
        if normalized == "text-embedding-3-small":
            return 1536
        if normalized == "text-embedding-3-large":
            return 3072
        # Safe default for modern OpenAI embedding models
        return 1536
    
    def embed_text(self, text: str) -> List[float]:
        """
        Generate embedding for a single text chunk
        
        Args:
            text: Text to embed
        
        Returns:
            Embedding vector as list of floats
        """
        try:
            start_time = time.time()
            
            # Use OpenAI client directly
            response = self.client.embeddings.create(
                model=self.model_name,
                input=text
            )
            embedding = response.data[0].embedding
            
            duration_ms = (time.time() - start_time) * 1000
            log_performance("Embed single text", duration_ms, text_length=len(text))
            
            return embedding
        
        except Exception as e:
            log_error(
                'EMBEDDING_ERROR',
                str(e),
                context={'text_length': len(text)}
            )
            raise
    
    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        """
        Generate embeddings for multiple text chunks with batch processing
        
        Args:
            texts: List of texts to embed
        
        Returns:
            List of embedding vectors
        """
        try:
            start_time = time.time()
            
            # OpenAI has a limit of 300,000 tokens per request
            # Process in batches to avoid this limit
            MAX_TOKENS_PER_REQUEST = 250000  # Conservative limit to be safe
            # Estimate average tokens per chunk (conservative estimate)
            AVG_TOKENS_PER_CHUNK = 250  # Increased estimate to be safer
            MAX_CHUNKS_PER_BATCH = MAX_TOKENS_PER_REQUEST // AVG_TOKENS_PER_CHUNK  # ~1000 chunks per batch
            
            all_embeddings = []
            
            # Process in batches
            for i in range(0, len(texts), MAX_CHUNKS_PER_BATCH):
                batch = texts[i:i + MAX_CHUNKS_PER_BATCH]
                logger.debug(f"Processing embedding batch {i//MAX_CHUNKS_PER_BATCH + 1}/{(len(texts) + MAX_CHUNKS_PER_BATCH - 1)//MAX_CHUNKS_PER_BATCH}")
                
                # Use OpenAI client directly for batch embedding
                response = self.client.embeddings.create(
                    model=self.model_name,
                    input=batch
                )
                batch_embeddings = [item.embedding for item in response.data]
                all_embeddings.extend(batch_embeddings)
            
            duration_ms = (time.time() - start_time) * 1000
            log_performance(
                "Embed batch of texts",
                duration_ms,
                batch_size=len(texts),
                total_chars=sum(len(t) for t in texts),
                batches=len(texts) // MAX_CHUNKS_PER_BATCH + (1 if len(texts) % MAX_CHUNKS_PER_BATCH else 0)
            )
            
            return all_embeddings
        
        except Exception as e:
            log_error(
                'BATCH_EMBEDDING_ERROR',
                str(e),
                context={'batch_size': len(texts)}
            )
            raise
    
    def embed_chunks(self, chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Embed document chunks
        
        Args:
            chunks: List of chunk dictionaries with 'content' key
        
        Returns:
            Chunks with 'embedding' key added
        """
        try:
            start_time = time.time()
            
            # Extract texts
            texts = [chunk['content'] for chunk in chunks]
            
            # Generate embeddings
            embeddings = self.embed_texts(texts)
            
            # Add embeddings to chunks
            for chunk, embedding in zip(chunks, embeddings):
                chunk['embedding'] = embedding
            
            duration_ms = (time.time() - start_time) * 1000
            logger.debug(f"Embedded {len(chunks)} chunks in {duration_ms:.2f}ms")
            
            return chunks
        
        except Exception as e:
            log_error(
                'CHUNK_EMBEDDING_ERROR',
                str(e),
                context={'chunk_count': len(chunks)}
            )
            raise
    
    def similarity_score(self, embedding1: List[float], embedding2: List[float]) -> float:
        """
        Calculate cosine similarity between two embeddings
        
        Args:
            embedding1: First embedding vector
            embedding2: Second embedding vector
        
        Returns:
            Similarity score between -1 and 1
        """
        arr1 = np.array(embedding1)
        arr2 = np.array(embedding2)
        
        # Cosine similarity
        dot_product = np.dot(arr1, arr2)
        norm1 = np.linalg.norm(arr1)
        norm2 = np.linalg.norm(arr2)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        return dot_product / (norm1 * norm2)
