"""
API Views for RAG system
Handles document upload, chat queries, and document management
"""
import os
import time
import re
from rest_framework import viewsets, status
from rest_framework.decorators import action
from rest_framework.response import Response
from rest_framework.parsers import MultiPartParser, FormParser
from django.db import transaction
from django.conf import settings

from .models import Document, DocumentChunk, ChatMessage
from .serializers import (
    DocumentSerializer,
    DocumentUploadSerializer,
    ChatMessageSerializer,
    ChatQuerySerializer,
)
from rag.pdf_processor import PDFProcessor
from rag.embedding_service import EmbeddingService
from rag.hybrid_search import HybridSearchService
from rag.retrieval_service import RetrievalService
from rag.llm_service import LLMService
from rag.logger import setup_logging, logger, log_error

setup_logging()


class DocumentViewSet(viewsets.ModelViewSet):
    """ViewSet for document management"""
    
    queryset = Document.objects.all()
    serializer_class = DocumentSerializer
    parser_classes = (MultiPartParser, FormParser)
    
    @action(detail=False, methods=['post'])
    def upload(self, request):
        """
        Upload and process a PDF document
        
        POST /api/documents/upload/
        """
        try:
            serializer = DocumentUploadSerializer(data=request.data)
            
            if not serializer.is_valid():
                return Response(
                    {'error': serializer.errors},
                    status=status.HTTP_400_BAD_REQUEST
                )
            
            # Create document record
            file_obj = serializer.validated_data['file']
            file_name = serializer.validated_data.get('name', file_obj.name)
            
            document = Document.objects.create(
                name=file_name,
                file=file_obj,
                file_size=file_obj.size,
                processing_status='processing',
            )
            
            # Save file
            file_path = document.file.path
            
            # Process PDF
            logger.info(f"\n📥 Starting document processing: {file_name}")
            
            processor = PDFProcessor(
                chunk_size=settings.RAG_CONFIG['CHUNK_SIZE'],
                chunk_overlap=settings.RAG_CONFIG['CHUNK_OVERLAP']
            )
            
            # Validate PDF
            is_valid, message = processor.validate_pdf(file_path)
            if not is_valid:
                document.processing_status = 'failed'
                document.error_message = message
                document.save()
                
                return Response(
                    {'error': message},
                    status=status.HTTP_400_BAD_REQUEST
                )
            
            # Process PDF into chunks
            chunks, doc_metadata = processor.process_pdf(file_path)
            
            # Update document metadata
            document.page_count = doc_metadata['page_count']
            
            # Generate embeddings
            logger.info(f"🔄 Generating embeddings for {len(chunks)} chunks...")
            try:
                embedding_service = EmbeddingService(
                    model_name=settings.RAG_CONFIG['EMBEDDINGS_MODEL']
                )
                chunks_with_embeddings = embedding_service.embed_chunks(chunks)
            except Exception as e:
                if "max_tokens_per_request" in str(e):
                    error_msg = f"Document too large for processing. The document contains {len(chunks)} chunks ({sum(c['token_count'] for c in chunks)} tokens), which exceeds OpenAI's limit. Try a smaller document or contact support."
                    logger.error(f"Document too large: {len(chunks)} chunks, {sum(c['token_count'] for c in chunks)} tokens")
                else:
                    error_msg = str(e)
                
                document.processing_status = 'failed'
                document.error_message = error_msg
                document.save()
                
                return Response(
                    {'error': error_msg},
                    status=status.HTTP_400_BAD_REQUEST
                )
            
            # Index in Qdrant
            logger.info(f"📦 Indexing chunks in Qdrant...")
            hybrid_search = HybridSearchService(
                qdrant_url=settings.RAG_CONFIG['QDRANT_URL'],
                collection_name=settings.RAG_CONFIG['QDRANT_COLLECTION_NAME']
            )
            hybrid_search.index_document(chunks_with_embeddings)
            
            # Save chunks to database
            with transaction.atomic():
                for chunk in chunks_with_embeddings:
                    point_id = hash((chunk.get('file_name', 'unknown'), chunk['chunk_index'])) % (10**9)
                    
                    DocumentChunk.objects.create(
                        document=document,
                        chunk_index=chunk['chunk_index'],
                        content=chunk['content'],
                        page_number=chunk['page_number'],
                        token_count=chunk['token_count'],
                        embedding_vector_id=str(point_id),
                        contains_figure=chunk['contains_figure'],
                        contains_table=chunk['contains_table'],
                        figure_references=chunk['figure_references'],
                        table_references=chunk['table_references'],
                    )
            
            # Update document status
            document.is_processed = True
            document.processing_status = 'completed'
            document.save()
            
            logger.info(f"✅ Document processing completed: {file_name}")
            logger.info(f"   Chunks created: {len(chunks)}")
            logger.info(f"   Pages: {document.page_count}")
            
            return Response(
                {
                    'success': True,
                    'document': DocumentSerializer(document).data,
                    'metadata': doc_metadata,
                },
                status=status.HTTP_201_CREATED
            )
        
        except Exception as e:
            log_error(
                'DOCUMENT_UPLOAD_ERROR',
                str(e),
                context={'file_name': request.data.get('file', 'unknown')}
            )
            
            if 'document' in locals():
                document.processing_status = 'failed'
                document.error_message = str(e)
                document.save()
            
            return Response(
                {'error': str(e)},
                status=status.HTTP_500_INTERNAL_SERVER_ERROR
            )
    
    @action(detail=True, methods=['delete'])
    def delete_document(self, request, pk=None):
        """Delete a document and its chunks"""
        try:
            document = self.get_object()
            document_name = document.name
            
            # Delete from Qdrant (would need collection cleanup)
            # For now, just delete from database
            document.delete()
            
            logger.info(f"🗑️ Deleted document: {document_name}")
            
            return Response(
                {'success': True, 'message': f'Document {document_name} deleted'},
                status=status.HTTP_200_OK
            )
        
        except Exception as e:
            log_error('DOCUMENT_DELETE_ERROR', str(e))
            return Response(
                {'error': str(e)},
                status=status.HTTP_500_INTERNAL_SERVER_ERROR
            )
    
    @action(detail=False, methods=['get'])
    def list_documents(self, request):
        """List all processed documents"""
        documents = Document.objects.filter(is_processed=True)
        serializer = DocumentSerializer(documents, many=True)
        return Response(serializer.data)


class ChatViewSet(viewsets.ViewSet):
    """ViewSet for chat operations"""
    
    GREETING_PATTERNS = [
        r'^\s*hi+\s*$',
        r'^\s*hello+\s*$',
        r'^\s*hey+\s*$',
        r"^\s*what'?s?\s*up+\s*$",
        r'^\s*yo+\s*$',
    ]

    @classmethod
    def _is_greeting(cls, query: str) -> bool:
        query_lower = (query or '').strip().lower()
        return any(re.match(pattern, query_lower) for pattern in cls.GREETING_PATTERNS)

    @staticmethod
    def _is_low_confidence_context(query: str, docs: list) -> bool:
        if not docs:
            return True
        query_l = query.lower()
        is_structured = any(x in query_l for x in ['figure', 'fig', 'table', 'tbl'])
        # Apply strict confidence gating only for figure/table-style queries.
        if not is_structured:
            return False

        # If query asks for explicit numeric reference and any chunk contains it, trust retrieval.
        numbers = re.findall(r"\d+(?:\.\d+)?", query_l)
        if numbers:
            for doc in docs[:8]:
                content_l = (doc.get('content') or '').lower()
                if any(num in content_l for num in numbers):
                    return False
                fig_refs = [str(x).lower() for x in doc.get('figure_references', [])]
                tbl_refs = [str(x).lower() for x in doc.get('table_references', [])]
                if any(num in ref for num in numbers for ref in fig_refs + tbl_refs):
                    return False

        best_overlap = 0.0
        for doc in docs[:5]:
            overlap = float(doc.get('overlap_score', 0) or 0)
            best_overlap = max(best_overlap, overlap)
        return best_overlap < 0.10
    
    @action(detail=False, methods=['post'])
    def query(self, request):
        """
        Process a chat query and return answer with citations
        
        POST /api/chat/query/
        {
            "query": "What is the main topic?",
            "top_k": 5,
            "include_metadata": true
        }
        """
        try:
            serializer = ChatQuerySerializer(data=request.data)
            
            if not serializer.is_valid():
                return Response(
                    {'error': serializer.errors},
                    status=status.HTTP_400_BAD_REQUEST
                )
            
            query = serializer.validated_data['query']
            top_k = serializer.validated_data.get('top_k', 5)
            include_metadata = serializer.validated_data.get('include_metadata', True)
            
            logger.info(f"\n{'='*80}")
            logger.info(f"🔍 Processing user query")
            logger.info(f"{'='*80}")
            logger.info(f"Query: {query[:100]}...")
            
            start_time = time.time()

            # Greeting small-talk should get a natural response without retrieval.
            if self._is_greeting(query):
                answer = (
                    "Hello. I am ready to help with your uploaded documents. "
                    "Ask me about a topic, figure, table, acronym, or page."
                )
                retrieval_time_ms = 0
                llm_response_time_ms = 0
                retrieved_chunks = []
                sources = []
                total_time_ms = (time.time() - start_time) * 1000

                ChatMessage.objects.create(
                    query=query,
                    response=answer,
                    query_type='semantic',
                    retrieved_chunks=[],
                    source_documents=[],
                    retrieval_time_ms=retrieval_time_ms,
                    llm_response_time_ms=llm_response_time_ms,
                    total_time_ms=total_time_ms,
                )

                response_data = {
                    'success': True,
                    'query': query,
                    'answer': answer,
                    'sources': [],
                    'metrics': {
                        'retrieval_time_ms': 0,
                        'llm_response_time_ms': 0,
                        'total_time_ms': round(total_time_ms, 2),
                        'retrieved_chunks_count': 0,
                    },
                }
                if include_metadata:
                    response_data['metadata'] = {
                        'query_type': 'GREETING',
                        'retrieved_chunks': [],
                        'retrieval_details': {
                            'dense_results': 0,
                            'sparse_results': 0,
                        }
                    }
                return Response(response_data, status=status.HTTP_200_OK)
            
            # Retrieve relevant context
            retrieval_start = time.time()
            retrieval_service = RetrievalService(
                qdrant_url=settings.RAG_CONFIG['QDRANT_URL'],
                collection_name=settings.RAG_CONFIG['QDRANT_COLLECTION_NAME']
            )
            
            retrieved_docs, retrieval_metadata = retrieval_service.retrieve(
                query=query,
                top_k=top_k
            )
            
            retrieval_time_ms = (time.time() - retrieval_start) * 1000
            
            if not retrieved_docs:
                answer = "The document does not contain this information."
                llm_response_time_ms = 0
                retrieved_chunks = []
                sources = []
            elif self._is_low_confidence_context(query, retrieved_docs):
                answer = "The document does not contain this information."
                llm_response_time_ms = 0
                retrieved_chunks = []
                sources = []
            else:
                # Prepare context for LLM
                contexts = [doc.get('content', '') for doc in retrieved_docs]
                source_info = [
                    {
                        'file_name': doc.get('file_name', 'unknown'),
                        'page_number': doc.get('page_number', 0),
                    }
                    for doc in retrieved_docs
                ]
                
                # Generate answer using LLM
                llm_start = time.time()
                llm_service = LLMService(
                    model_name=settings.RAG_CONFIG['LLM_MODEL'],
                    temperature=settings.RAG_CONFIG['TEMPERATURE']
                )
                
                llm_result = llm_service.generate_answer(
                    query=query,
                    context=contexts,
                    source_info=source_info
                )
                
                llm_response_time_ms = (time.time() - llm_start) * 1000
                answer = llm_result.get('answer', 'Sorry, I could not generate an answer.')
                sources = llm_result.get('sources', [])
                
                # Prepare retrieved chunks info
                retrieved_chunks = [
                    {
                        'chunk_id': doc.get('chunk_id', 'unknown'),
                        'file_name': doc.get('file_name', 'unknown'),
                        'page_number': doc.get('page_number', 0),
                        'combined_score': round(doc.get('combined_score', 0), 4),
                    }
                    for doc in retrieved_docs
                ]
            
            total_time_ms = (time.time() - start_time) * 1000
            
            # Save to database
            query_type = retrieval_metadata.get('query_type', 'SEMANTIC_QUERY')
            chat_message = ChatMessage.objects.create(
                query=query,
                response=answer,
                query_type=query_type,
                retrieved_chunks=[c.get('chunk_id', 'unknown') for c in retrieved_chunks],
                source_documents=sources,
                retrieval_time_ms=retrieval_time_ms,
                llm_response_time_ms=llm_response_time_ms,
                total_time_ms=total_time_ms,
            )
            
            # Log final metrics
            logger.info(f"\n{'='*80}")
            logger.info(f"✅ QUERY PROCESSING COMPLETE")
            logger.info(f"{'='*80}")
            logger.info(f"Retrieval Time: {retrieval_time_ms:.2f}ms")
            logger.info(f"LLM Response Time: {llm_response_time_ms:.2f}ms")
            logger.info(f"Total Time: {total_time_ms:.2f}ms")
            logger.info(f"Retrieved Chunks: {len(retrieved_chunks)}")
            logger.info("=============================================================")
            logger.info(f"Retrieved Chunks: {retrieved_chunks}")
            logger.info("=============================================================")
            logger.info(f"Sources: {len(sources)}")
            logger.info(f"{'='*80}\n")
            
            response_data = {
                'success': True,
                'query': query,
                'answer': answer,
                'sources': sources,
                'metrics': {
                    'retrieval_time_ms': round(retrieval_time_ms, 2),
                    'llm_response_time_ms': round(llm_response_time_ms, 2),
                    'total_time_ms': round(total_time_ms, 2),
                    'retrieved_chunks_count': len(retrieved_chunks),
                },
            }
            
            if include_metadata:
                response_data['metadata'] = {
                    'query_type': query_type,
                    'retrieved_chunks': retrieved_chunks,
                    'retrieval_details': {
                        'dense_results': retrieval_metadata.get('dense_results_count', 0),
                        'sparse_results': retrieval_metadata.get('sparse_results_count', 0),
                    }
                }
            
            return Response(response_data, status=status.HTTP_200_OK)
        
        except Exception as e:
            log_error(
                'CHAT_QUERY_ERROR',
                str(e),
                context={'query': request.data.get('query', 'unknown')[:100]}
            )
            
            return Response(
                {'error': str(e)},
                status=status.HTTP_500_INTERNAL_SERVER_ERROR
            )
    
    @action(detail=False, methods=['get'])
    def chat_history(self, request):
        """Get chat history"""
        messages = ChatMessage.objects.all().order_by('-created_at')[:100]
        serializer = ChatMessageSerializer(messages, many=True)
        return Response(serializer.data)
