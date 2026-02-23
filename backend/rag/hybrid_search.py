"""
Hybrid Search Module
Combines dense (embedding) and sparse (BM25) search for improved retrieval
"""
import time
from typing import List, Dict, Any, Tuple
import json
import re

from qdrant_client import QdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchValue, HnswConfigDiff
from qdrant_client.models import PointStruct
import numpy as np

from django.conf import settings

from .logger import setup_logging, logger, log_retrieval_metrics, log_error
from .embedding_service import EmbeddingService

setup_logging()


class BM25Search:

    """Simple BM25-like sparse search implementation"""
    
    def __init__(self):
        self.documents = {}
        self.vocab = {}
        self.doc_freq = {}
    
    def index_text(self, doc_id: str, text: str):
        """Index a document for BM25 search"""
        tokens = self._tokenize(text.lower())
        self.documents[doc_id] = tokens
        
        for token in set(tokens):
            self.doc_freq[token] = self.doc_freq.get(token, 0) + 1
            if token not in self.vocab:
                self.vocab[token] = []
            self.vocab[token].append(doc_id)
    
    def search(self, query: str, top_k: int = 5) -> List[Tuple[str, float]]:
        """Search using BM25-like scoring"""
        query_tokens = self._tokenize(query.lower())
        scores = {}
        
        total_docs = len(self.documents)
        
        for token in query_tokens:
            if token not in self.vocab:
                continue
            
            idf = np.log((total_docs - len(self.vocab[token]) + 0.5) / 
                         (len(self.vocab[token]) + 0.5) + 1)
            
            for doc_id in self.vocab[token]:
                if doc_id not in scores:
                    scores[doc_id] = 0
                
                doc_tokens = self.documents[doc_id]
                tf = doc_tokens.count(token) / len(doc_tokens) if doc_tokens else 0
                scores[doc_id] += tf * idf
        
        # Sort and return top k
        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return ranked[:top_k]
    
    @staticmethod
    def _tokenize(text: str) -> List[str]:
        """Tokenize while preserving figure/table number patterns like 1.3."""
        raw_tokens = re.findall(r"[a-zA-Z]+(?:\d+)?|\d+(?:\.\d+)+|\d+", text.lower())
        tokens: List[str] = []
        for token in raw_tokens:
            if re.fullmatch(r"\d+(?:\.\d+)+", token):
                tokens.append(token)  # keep refs like 1.3
            elif token.isdigit():
                if len(token) >= 2:
                    tokens.append(token)
            elif len(token) > 2:
                tokens.append(token)
        return tokens


class HybridSearchService:
    """Hybrid search combining dense and sparse retrieval"""
    
    def __init__(self, qdrant_url: str = None, collection_name: str = None):
        """
        Initialize hybrid search service
        
        Args:
            qdrant_url: Qdrant server URL
            collection_name: Collection name in Qdrant
        """
        self.qdrant_url = qdrant_url or settings.RAG_CONFIG['QDRANT_URL']
        self.collection_name = collection_name or settings.RAG_CONFIG['QDRANT_COLLECTION_NAME']
        
        # Initialize Qdrant client with timeout configuration
        self.qdrant_client = QdrantClient(
            url=self.qdrant_url,
            timeout=30  # 30 second timeout
        )
        
        # Initialize embedding service
        self.embedding_service = EmbeddingService()
        
        # BM25 search
        self.bm25_search = BM25Search()
        self.bm25_chunk_metadata = {}
        
        logger.info(f" HybridSearchService initialized")
        logger.info(f"  Qdrant URL: {self.qdrant_url}")
        logger.info(f"  Collection: {self.collection_name}")

    @staticmethod
    def _extract_query_features(query: str) -> Dict[str, Any]:
        query_l = (query or "").lower()
        query_terms = BM25Search._tokenize(query_l)
        number_refs = re.findall(r"\d+(?:\.\d+)+|\d+", query_l)
        definition_subject = None
        m = re.search(r"\bwhat\s+is\s+(.+?)(?:\?|$)", query_l)
        if m:
            definition_subject = m.group(1).strip()
        return {
            "query_terms": set(query_terms),
            "number_refs": set(number_refs),
            "query_l": query_l,
            "definition_subject": definition_subject,
        }

    @staticmethod
    def _match_ratio(query_terms: set, content: str) -> float:
        if not query_terms:
            return 0.0
        content_terms = set(BM25Search._tokenize((content or "").lower()))
        if not content_terms:
            return 0.0
        return len(query_terms.intersection(content_terms)) / max(len(query_terms), 1)

    @staticmethod
    def _noise_penalty(content: str) -> float:
        text = content or ""
        if not text:
            return 0.2
        non_alnum = sum(1 for c in text if not c.isalnum() and not c.isspace())
        ratio = non_alnum / max(len(text), 1)
        if ratio > 0.35:
            return 0.15
        if ratio > 0.25:
            return 0.07
        return 0.0

    def _qdrant_points_count(self) -> int:
        """Get current points count for the collection, or 0 if unavailable."""
        try:
            info = self.qdrant_client.get_collection(self.collection_name)
            return getattr(info, "points_count", 0) or 0
        except Exception:
            return 0

    def _ensure_bm25_from_db(self):
        """Hydrate in-memory BM25 index from SQLite chunks when process starts."""
        if self.bm25_search.documents:
            return

        from core.models import DocumentChunk

        chunks = (
            DocumentChunk.objects
            .select_related('document')
            .filter(document__is_processed=True)
            .values(
                'embedding_vector_id',
                'content',
                'page_number',
                'chunk_index',
                'contains_figure',
                'contains_table',
                'figure_references',
                'table_references',
                'document__name',
            )
        )

        indexed_count = 0
        for chunk in chunks.iterator():
            chunk_id = str(chunk['embedding_vector_id'])
            content = chunk.get('content') or ''
            if not content:
                continue

            self.bm25_search.index_text(chunk_id, content)
            self.bm25_chunk_metadata[chunk_id] = {
                'content': content,
                'file_name': chunk.get('document__name') or 'Unknown',
                'page_number': chunk.get('page_number') or 0,
                'chunk_index': chunk.get('chunk_index') or 0,
                'token_count': len(content) // 4,
                'contains_figure': bool(chunk.get('contains_figure')),
                'contains_table': bool(chunk.get('contains_table')),
                'figure_references': chunk.get('figure_references') or [],
                'table_references': chunk.get('table_references') or [],
                'chunk_id': chunk_id,
            }
            indexed_count += 1

        logger.info(f" BM25 hydrated from DB chunks: {indexed_count}")
    
    def ensure_collection(self, vector_size: int = 1536):
        """Ensure collection exists in Qdrant"""
        try:
            # Try to get collection info - this will raise if collection doesn't exist
            collection_info = self.qdrant_client.get_collection(self.collection_name)
            points_count = getattr(collection_info, 'points_count', 0) or 0

            current_vector_size = None
            try:
                vectors_cfg = collection_info.config.params.vectors
                if hasattr(vectors_cfg, 'size'):
                    current_vector_size = vectors_cfg.size
                elif isinstance(vectors_cfg, dict) and vectors_cfg:
                    first_key = next(iter(vectors_cfg))
                    current_vector_size = getattr(vectors_cfg[first_key], 'size', None)
            except Exception:
                current_vector_size = None

            if current_vector_size and int(current_vector_size) != int(vector_size):
                from qdrant_client.http import models
                if points_count == 0:
                    logger.warning(
                        f"Collection '{self.collection_name}' vector size mismatch "
                        f"({current_vector_size} != {vector_size}); recreating empty collection."
                    )
                    self.qdrant_client.recreate_collection(
                        collection_name=self.collection_name,
                        vectors_config=models.VectorParams(
                            size=vector_size,
                            distance=models.Distance.COSINE
                        )
                    )
                else:
                    raise ValueError(
                        f"Collection '{self.collection_name}' uses {current_vector_size} dimensions "
                        f"but embedding model needs {vector_size}. Reindex documents."
                    )
            else:
                logger.debug(
                    f"Collection '{self.collection_name}' exists with "
                    f"{points_count if points_count is not None else 'unknown'} vectors"
                )
        except Exception as e:
            # Check if it's actually a "not found" error
            error_str = str(e).lower()
            if "not found" in error_str or "doesn't exist" in error_str or "no such" in error_str or "not exist" in error_str:
                logger.info(f"Creating collection '{self.collection_name}'...")
                # For newer qdrant-client versions, use vectors_config correctly
                from qdrant_client.http import models
                try:
                    self.qdrant_client.create_collection(
                        collection_name=self.collection_name,
                        vectors_config=models.VectorParams(
                            size=vector_size,
                            distance=models.Distance.COSINE
                        )
                    )
                    logger.info(f"Collection created successfully")
                except Exception as create_error:
                    # Check if it's a "collection already exists" error
                    create_error_str = str(create_error).lower()
                    if "already exists" in create_error_str or "409" in str(create_error) or "conflict" in create_error_str.lower():
                        logger.debug(f"Collection '{self.collection_name}' already exists, continuing...")
                    else:
                        logger.error(f"Failed to create collection: {create_error}")
                        raise
            else:
                # Log the error but continue - sometimes the error is just a parsing issue
                logger.warning(f"Warning checking collection: {e}. Attempting to continue...")
                # Check if collection exists anyway
                try:
                    self.qdrant_client.get_collection(self.collection_name)
                    logger.debug(f"Collection '{self.collection_name}' confirmed to exist")
                except:
                    # If it really doesn't exist, try to create it with more robust error handling
                    try:
                        from qdrant_client.http import models
                        self.qdrant_client.create_collection(
                            collection_name=self.collection_name,
                            vectors_config=models.VectorParams(
                                size=vector_size,
                                distance=models.Distance.COSINE
                            )
                        )
                        logger.info(f"Collection created successfully after error handling")
                    except Exception as create_error:
                        # Check if it's a "collection already exists" error
                        create_error_str = str(create_error).lower()
                        if "already exists" in create_error_str or "409" in str(create_error) or "conflict" in create_error_str.lower():
                            logger.debug(f"Collection '{self.collection_name}' already exists, continuing...")
                        else:
                            logger.error(f"Failed to create collection: {create_error}")
                            raise
    
    def index_document(self, chunks: List[Dict[str, Any]]) -> int:
        """
        Index document chunks in Qdrant and BM25 with retry logic and smaller batches
        
        Args:
            chunks: List of chunks with content and embeddings
        
        Returns:
            Number of chunks indexed
        """
        try:
            start_time = time.time()
            vector_size = len(chunks[0].get('embedding', [])) if chunks else self.embedding_service.vector_size
            self.ensure_collection(vector_size=vector_size)
            
            # Process in smaller batches to avoid connection timeouts
            BATCH_SIZE = 100  # Smaller batch size for Qdrant
            total_points = 0
            
            for i in range(0, len(chunks), BATCH_SIZE):
                batch = chunks[i:i + BATCH_SIZE]
                batch_num = (i // BATCH_SIZE) + 1
                total_batches = (len(chunks) + BATCH_SIZE - 1) // BATCH_SIZE
                
                logger.info(f"Processing batch {batch_num}/{total_batches} ({len(batch)} chunks)")
                
                points = []
                for idx, chunk in enumerate(batch):
                    # Use global index to maintain unique IDs across batches
                    global_idx = i + idx
                    point_id = hash((chunk.get('file_name', 'unknown'), global_idx)) % (10**9)
                    
                    point = PointStruct(
                        id=point_id,
                        vector=chunk['embedding'],
                        payload={
                            'content': chunk['content'],
                            'file_name': chunk.get('file_name', 'unknown'),
                            'page_number': chunk.get('page_number', 0),
                            'chunk_index': chunk.get('chunk_index', global_idx),
                            'token_count': chunk.get('token_count', 0),
                            'contains_figure': chunk.get('contains_figure', False),
                            'contains_table': chunk.get('contains_table', False),
                            'figure_references': chunk.get('figure_references', []),
                            'table_references': chunk.get('table_references', []),
                        }
                    )
                    points.append(point)
                    
                    # Index for BM25
                    self.bm25_search.index_text(str(point_id), chunk['content'])
                
                # Upsert to Qdrant with retry logic
                max_retries = 3
                for attempt in range(max_retries):
                    try:
                        if points:
                            self.qdrant_client.upsert(
                                collection_name=self.collection_name,
                                points=points
                            )
                            total_points += len(points)
                            logger.debug(f"Batch {batch_num} indexed successfully")
                            break
                    except Exception as e:
                        if attempt == max_retries - 1:
                            raise  # Re-raise on final attempt
                        logger.warning(f"Batch {batch_num} attempt {attempt + 1} failed: {str(e)[:100]}... Retrying...")
                        time.sleep(2 ** attempt)  # Exponential backoff
                
            duration_ms = (time.time() - start_time) * 1000
            logger.info(f" Indexed {total_points} chunks in {duration_ms:.2f}ms across {total_batches} batches")
            
            return total_points
        
        except Exception as e:
            log_error(
                'INDEXING_ERROR',
                str(e),
                context={'chunk_count': len(chunks)}
            )
            raise
    
    def hybrid_search(
        self,
        query: str,
        top_k: int = 3,
        dense_weight: float = 0.7,
        sparse_weight: float = 0.3
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """
        Perform hybrid search combining dense and sparse results
        
        Args:
            query: Search query
            top_k: Number of results to return
            dense_weight: Weight for dense search (0.0-1.0)
            sparse_weight: Weight for sparse search (0.0-1.0)
        
        Returns:
            Tuple of (results, metrics)
        """
        try:
            start_time = time.time()
            self.ensure_collection(vector_size=self.embedding_service.vector_size)
            self._ensure_bm25_from_db()

            dense_results = []
            points_count = self._qdrant_points_count()

            # Run dense retrieval only when vectors exist.
            if points_count > 0:
                query_embedding = self.embedding_service.embed_text(query)

                # Search in Qdrant (support both old and new qdrant-client APIs)
                try:
                    if hasattr(self.qdrant_client, "query_points"):
                        raw_dense_results = self.qdrant_client.query_points(
                            collection_name=self.collection_name,
                            query=query_embedding,
                            limit=top_k,
                        )
                        dense_results = getattr(raw_dense_results, "points", raw_dense_results)
                    else:
                        dense_results = self.qdrant_client.search(
                            collection_name=self.collection_name,
                            query_vector=query_embedding,
                            limit=top_k,
                        )
                except Exception as search_error:
                    # If collection was removed between checks, recreate and retry once.
                    if "not found" in str(search_error).lower() and "collection" in str(search_error).lower():
                        self.ensure_collection(vector_size=self.embedding_service.vector_size)
                        if hasattr(self.qdrant_client, "query_points"):
                            raw_dense_results = self.qdrant_client.query_points(
                                collection_name=self.collection_name,
                                query=query_embedding,
                                limit=top_k,
                            )
                            dense_results = getattr(raw_dense_results, "points", raw_dense_results)
                        else:
                            dense_results = self.qdrant_client.search(
                                collection_name=self.collection_name,
                                query_vector=query_embedding,
                                limit=top_k,
                            )
                    else:
                        raise
            
            dense_result_dict = {
                str(result.id): {
                    **result.payload,
                    'dense_score': result.score,
                    'chunk_id': str(result.id),
                }
                for result in dense_results
            }
            
            # Sparse search using BM25
            sparse_results = self.bm25_search.search(query, top_k=top_k * 2)
            sparse_result_dict = {
                str(doc_id): {'sparse_score': score, 'chunk_id': str(doc_id)}
                for doc_id, score in sparse_results
            }
            
            # Merge results
            merged_scores = {}
            
            # Add dense results
            for chunk_id, result in dense_result_dict.items():
                merged_scores[chunk_id] = {
                    'dense_score': result['dense_score'],
                    'sparse_score': 0.0,
                    'content': result['content'],
                    'file_name': result['file_name'],
                    'page_number': result['page_number'],
                    'chunk_index': result['chunk_index'],
                    'token_count': result['token_count'],
                    'contains_figure': result['contains_figure'],
                    'contains_table': result['contains_table'],
                    'figure_references': result['figure_references'],
                    'table_references': result['table_references'],
                }
            
            # Add sparse results
            max_sparse_score = max([s for _, s in sparse_results], default=1.0)
            for chunk_id, result in sparse_result_dict.items():
                normalized_sparse = result['sparse_score'] / max_sparse_score if max_sparse_score > 0 else 0
                
                if chunk_id in merged_scores:
                    merged_scores[chunk_id]['sparse_score'] = normalized_sparse
                else:
                    chunk_meta = self.bm25_chunk_metadata.get(str(chunk_id), {})
                    merged_scores[chunk_id] = {
                        'dense_score': 0.0,
                        'sparse_score': normalized_sparse,
                        'content': chunk_meta.get('content', ''),
                        'file_name': chunk_meta.get('file_name', 'Unknown'),
                        'page_number': chunk_meta.get('page_number', 0),
                        'chunk_index': chunk_meta.get('chunk_index', 0),
                        'token_count': chunk_meta.get('token_count', 0),
                        'contains_figure': chunk_meta.get('contains_figure', False),
                        'contains_table': chunk_meta.get('contains_table', False),
                        'figure_references': chunk_meta.get('figure_references', []),
                        'table_references': chunk_meta.get('table_references', []),
                        'chunk_id': str(chunk_id),  # Add missing chunk_id
                    }
            
            # Calculate combined scores + query-aware reranking signals
            query_features = self._extract_query_features(query)
            query_terms = query_features["query_terms"]
            number_refs = query_features["number_refs"]
            query_l = query_features["query_l"]
            definition_subject = query_features.get("definition_subject")

            for chunk_id, result in merged_scores.items():
                base_score = (
                    result['dense_score'] * dense_weight +
                    result['sparse_score'] * sparse_weight
                )

                content = result.get('content', '') or ''
                content_l = content.lower()
                overlap = self._match_ratio(query_terms, content)

                phrase_boost = 0.0
                if len(query_l) > 6 and query_l in content_l:
                    phrase_boost += 0.12

                ref_boost = 0.0
                if number_refs:
                    for num in number_refs:
                        if num in content_l:
                            ref_boost += 0.06
                        if any(num in str(f).lower() for f in result.get('figure_references', [])):
                            ref_boost += 0.12
                        if any(num in str(t).lower() for t in result.get('table_references', [])):
                            ref_boost += 0.12
                    ref_boost = min(ref_boost, 0.25)

                figure_table_hint_boost = 0.0
                if ("figure" in query_l or "fig" in query_l) and result.get('contains_figure'):
                    figure_table_hint_boost += 0.1
                if ("table" in query_l or "tbl" in query_l) and result.get('contains_table'):
                    figure_table_hint_boost += 0.1

                definition_boost = 0.0
                if definition_subject:
                    subj_terms = [t for t in BM25Search._tokenize(definition_subject) if len(t) > 2]
                    if subj_terms and all(t in content_l for t in subj_terms):
                        definition_boost += 0.08
                        subj_phrase = r"\s+".join([re.escape(t) for t in subj_terms[:3]])
                        if re.search(rf"{subj_phrase}.{{0,60}}\\b(is|are|refers to|defined as|means)\\b", content_l):
                            definition_boost += 0.14
                    # penalize pure table caption chunks for definition questions
                    if content_l.startswith("table") or "table " in content_l[:40]:
                        definition_boost -= 0.06

                penalty = self._noise_penalty(content)

                result['combined_score'] = (
                    base_score
                    + (0.35 * overlap)
                    + phrase_boost
                    + ref_boost
                    + figure_table_hint_boost
                    + definition_boost
                    - penalty
                )
                result['overlap_score'] = overlap
            
            # Sort by combined score
            ranked_results = sorted(
                merged_scores.items(),
                key=lambda x: x[1]['combined_score'],
                reverse=True
            )[:top_k]
            
            # Prepare output
            output_results = [
                {
                    'chunk_id': result.get('chunk_id', 'unknown'),
                    'content': result['content'],
                    'file_name': result['file_name'],
                    'page_number': result['page_number'],
                    'chunk_index': result['chunk_index'],
                    'combined_score': result['combined_score'],
                    'dense_score': result['dense_score'],
                    'sparse_score': result['sparse_score'],
                    'contains_figure': result['contains_figure'],
                    'contains_table': result['contains_table'],
                    'figure_references': result['figure_references'],
                    'table_references': result['table_references'],
                }
                for _, result in ranked_results
            ]
            
            retrieval_time_ms = (time.time() - start_time) * 1000
            
            # Metrics
            metrics = {
                'dense_results_count': len(dense_result_dict),
                'sparse_results_count': len(sparse_result_dict),
                'merged_results_count': len(output_results),
                'retrieval_time_ms': retrieval_time_ms,
                'top_scores': [r['combined_score'] for r in output_results],
                'retrieved_chunk_ids': [r.get('chunk_id', 'unknown') for r in output_results],
            }
            
            log_retrieval_metrics(
                query=query,
                query_type='HYBRID',
                dense_results_count=metrics['dense_results_count'],
                sparse_results_count=metrics['sparse_results_count'],
                merged_results_count=metrics['merged_results_count'],
                retrieval_time_ms=metrics['retrieval_time_ms'],
                top_scores=metrics['top_scores'],
                retrieved_chunk_ids=metrics['retrieved_chunk_ids'][:5]
            )
            
            return output_results, metrics
        
        except Exception as e:
            log_error(
                'HYBRID_SEARCH_ERROR',
                str(e),
                context={'query': query[:100]}
            )
            raise
