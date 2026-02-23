"""
Django admin configuration
"""
from django.contrib import admin
from .models import Document, DocumentChunk, ChatMessage


@admin.register(Document)
class DocumentAdmin(admin.ModelAdmin):
    list_display = ('name', 'uploaded_at', 'page_count', 'processing_status', 'is_processed')
    list_filter = ('processing_status', 'is_processed', 'uploaded_at')
    search_fields = ('name',)
    readonly_fields = ('id', 'uploaded_at', 'updated_at', 'file_size', 'is_processed')
    
    fieldsets = (
        ('General', {'fields': ('id', 'name', 'file', 'file_size')}),
        ('Content', {'fields': ('page_count', 'processing_status', 'is_processed')}),
        ('Metadata', {'fields': ('error_message',)}),
        ('Timestamps', {'fields': ('uploaded_at', 'updated_at')}),
    )


@admin.register(DocumentChunk)
class DocumentChunkAdmin(admin.ModelAdmin):
    list_display = ('document', 'chunk_index', 'page_number', 'token_count', 'contains_figure', 'contains_table')
    list_filter = ('document', 'contains_figure', 'contains_table', 'page_number')
    search_fields = ('document__name', 'content')
    readonly_fields = ('id', 'created_at')
    
    fieldsets = (
        ('Document', {'fields': ('id', 'document', 'chunk_index')}),
        ('Content', {'fields': ('content', 'page_number', 'token_count')}),
        ('Embeddings', {'fields': ('embedding_vector_id',)}),
        ('Metadata', {'fields': ('contains_figure', 'contains_table', 'figure_references', 'table_references')}),
        ('Timestamps', {'fields': ('created_at',)}),
    )


@admin.register(ChatMessage)
class ChatMessageAdmin(admin.ModelAdmin):
    list_display = ('query', 'query_type', 'created_at', 'total_time_ms')
    list_filter = ('query_type', 'created_at')
    search_fields = ('query', 'response')
    readonly_fields = ('id', 'created_at')
    
    fieldsets = (
        ('Query', {'fields': ('id', 'query', 'query_type')}),
        ('Response', {'fields': ('response',)}),
        ('Retrieval', {'fields': ('retrieved_chunks', 'source_documents')}),
        ('Metrics', {'fields': ('retrieval_time_ms', 'llm_response_time_ms', 'total_time_ms')}),
        ('Timestamps', {'fields': ('created_at',)}),
    )
