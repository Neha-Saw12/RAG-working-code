"""
Models for document management and chat history
"""
from django.db import models
from django.core.validators import FileExtensionValidator
import uuid

class Document(models.Model):
    """Model for storing uploaded PDF documents"""
    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    name = models.CharField(max_length=255)
    file = models.FileField(
        upload_to='documents/',
        validators=[FileExtensionValidator(allowed_extensions=['pdf'])]
    )
    uploaded_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)
    file_size = models.BigIntegerField(help_text="File size in bytes")
    page_count = models.IntegerField(default=0)
    is_processed = models.BooleanField(default=False)
    processing_status = models.CharField(
        max_length=50,
        choices=[
            ('pending', 'Pending'),
            ('processing', 'Processing'),
            ('completed', 'Completed'),
            ('failed', 'Failed'),
        ],
        default='pending'
    )
    error_message = models.TextField(blank=True, null=True)
    
    class Meta:
        ordering = ['-uploaded_at']
        verbose_name = 'Document'
        verbose_name_plural = 'Documents'
    
    def __str__(self):
        return f"{self.name} ({self.file_size} bytes)"


class DocumentChunk(models.Model):
    """Model for storing document chunks with metadata"""
    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    document = models.ForeignKey(Document, on_delete=models.CASCADE, related_name='chunks')
    chunk_index = models.IntegerField()
    content = models.TextField()
    page_number = models.IntegerField()
    token_count = models.IntegerField()
    embedding_vector_id = models.CharField(max_length=255, unique=True)  # Qdrant point ID
    
    # Figure/Table detection
    contains_figure = models.BooleanField(default=False)
    contains_table = models.BooleanField(default=False)
    figure_references = models.JSONField(default=list)  # List of detected figures: ["Figure 3.2", "Fig. 4"]
    table_references = models.JSONField(default=list)   # List of detected tables: ["Table 2.1"]
    
    created_at = models.DateTimeField(auto_now_add=True)
    
    class Meta:
        ordering = ['document', 'chunk_index']
        verbose_name = 'Document Chunk'
        verbose_name_plural = 'Document Chunks'
        indexes = [
            models.Index(fields=['document', 'chunk_index']),
        ]
    
    def __str__(self):
        return f"{self.document.name} - Chunk {self.chunk_index} (Page {self.page_number})"


class ChatMessage(models.Model):
    """Model for storing chat history"""
    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    query = models.TextField()
    response = models.TextField()
    query_type = models.CharField(
        max_length=50,
        choices=[
            ('semantic', 'Semantic Query'),
            ('figure', 'Figure Query'),
            ('table', 'Table Query'),
        ],
        default='semantic'
    )
    retrieved_chunks = models.JSONField(default=list)  # List of chunk IDs and metadata
    source_documents = models.JSONField(default=list)  # List of source files and pages
    retrieval_time_ms = models.FloatField()
    llm_response_time_ms = models.FloatField()
    total_time_ms = models.FloatField()
    created_at = models.DateTimeField(auto_now_add=True)
    
    class Meta:
        ordering = ['-created_at']
        verbose_name = 'Chat Message'
        verbose_name_plural = 'Chat Messages'
    
    def __str__(self):
        return f"{self.query[:100]}... ({self.query_type})"
