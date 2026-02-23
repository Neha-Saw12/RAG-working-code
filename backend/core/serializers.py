"""
Serializers for REST API
"""
from rest_framework import serializers
from .models import Document, DocumentChunk, ChatMessage


class DocumentChunkSerializer(serializers.ModelSerializer):
    class Meta:
        model = DocumentChunk
        fields = [
            'id', 'document', 'chunk_index', 'page_number',
            'token_count', 'contains_figure', 'contains_table',
            'figure_references', 'table_references'
        ]


class DocumentSerializer(serializers.ModelSerializer):
    chunks = DocumentChunkSerializer(many=True, read_only=True)
    chunk_count = serializers.SerializerMethodField()
    
    class Meta:
        model = Document
        fields = [
            'id', 'name', 'file', 'uploaded_at', 'file_size',
            'page_count', 'is_processed', 'processing_status',
            'error_message', 'chunk_count', 'chunks'
        ]
        read_only_fields = ['id', 'uploaded_at', 'file_size', 'page_count', 'is_processed']
    
    def get_chunk_count(self, obj):
        return obj.chunks.count()


class DocumentUploadSerializer(serializers.ModelSerializer):
    class Meta:
        model = Document
        fields = ['name', 'file']


class ChatMessageSerializer(serializers.ModelSerializer):
    class Meta:
        model = ChatMessage
        fields = [
            'id', 'query', 'response', 'query_type',
            'retrieved_chunks', 'source_documents',
            'retrieval_time_ms', 'llm_response_time_ms',
            'total_time_ms', 'created_at'
        ]
        read_only_fields = ['id', 'created_at']


class ChatQuerySerializer(serializers.Serializer):
    """Serializer for incoming chat queries"""
    query = serializers.CharField(max_length=2000, required=True)
    top_k = serializers.IntegerField(default=5, required=False)
    include_metadata = serializers.BooleanField(default=True, required=False)
