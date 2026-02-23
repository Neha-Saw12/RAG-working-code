"""
Advanced logging configuration for RAG system
"""


import sys
import logging

handler = logging.StreamHandler(sys.stdout)
handler.setFormatter(logging.Formatter(
    "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
))
handler.stream.reconfigure(encoding="utf-8")

logger = logging.getLogger("rag")
logger.setLevel(logging.INFO)
logger.addHandler(handler)
import logging
import sys
from datetime import datetime
from typing import Any, Dict

# Create logger for RAG system
logger = logging.getLogger('rag')

class ColoredFormatter(logging.Formatter):
    """Custom formatter with color output for terminal"""
    
    # ANSI color codes
    COLORS = {
        'DEBUG': '\033[36m',      # Cyan
        'INFO': '\033[32m',       # Green
        'WARNING': '\033[33m',    # Yellow
        'ERROR': '\033[31m',      # Red
        'CRITICAL': '\033[41m',   # Red background
        'RESET': '\033[0m'        # Reset
    }
    
    def format(self, record):
        levelname = record.levelname
        if levelname in self.COLORS:
            record.levelname = f"{self.COLORS[levelname]}[{levelname}]{self.COLORS['RESET']}"
        return super().format(record)


def setup_logging():
    """Setup logging configuration"""
    if logger.handlers:  # Logger already configured
        return
    
    # Console handler with color and UTF-8 encoding
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.DEBUG)
    # Set encoding to handle Unicode characters properly on Windows
    if hasattr(console_handler.stream, 'reconfigure'):
        try:
            console_handler.stream.reconfigure(encoding='utf-8')
        except:
            pass  # Ignore if reconfigure is not available
    # Fallback: replace problematic characters
    console_handler.stream.errors = 'replace'
    
    formatter = ColoredFormatter(
        '%(levelname)s %(asctime)s [%(name)s:%(funcName)s:%(lineno)d] %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    console_handler.setFormatter(formatter)
    
    logger.addHandler(console_handler)
    logger.setLevel(logging.DEBUG)


def log_performance(operation_name: str, duration_ms: float, **metadata):
    """Log performance metrics"""
    setup_logging()
    msg = f"  {operation_name} completed in {duration_ms:.2f}ms"
    if metadata:
        msg += f" | {' | '.join([f'{k}={v}' for k, v in metadata.items()])}"
    logger.info(msg)


def log_retrieval_metrics(
    query: str,
    query_type: str,
    dense_results_count: int,
    sparse_results_count: int,
    merged_results_count: int,
    retrieval_time_ms: float,
    top_scores: list = None,
    retrieved_chunk_ids: list = None
):
    """Log retrieval operation details"""
    setup_logging()
    logger.info(f"\n{'='*80}")
    logger.info(f" RETRIEVAL METRICS")
    logger.info(f"{'='*80}")
    logger.info(f"Query: {query[:100]}...")
    logger.info(f"Query Type: {query_type}")
    logger.info(f"Dense Search Results: {dense_results_count}")
    logger.info(f"Sparse (BM25) Search Results: {sparse_results_count}")
    logger.info(f"Merged Results: {merged_results_count}")
    logger.info(f"Retrieval Latency: {retrieval_time_ms:.2f}ms")
    
    if top_scores:
        logger.info(f"Top Relevance Scores: {[f'{score:.4f}' for score in top_scores[:3]]}")
    
    if retrieved_chunk_ids:
        logger.info(f"Retrieved Chunk IDs: {retrieved_chunk_ids[:5]}")
    
    logger.info(f"{'='*80}\n")


def log_llm_operation(
    operation: str,
    model: str,
    duration_ms: float,
    input_tokens: int = None,
    output_tokens: int = None,
    total_tokens: int = None
):
    """Log LLM operation metrics"""
    setup_logging()
    logger.info(f"\n{'='*80}")
    logger.info(f" LLM OPERATION")
    logger.info(f"{'='*80}")
    logger.info(f"Operation: {operation}")
    logger.info(f"Model: {model}")
    logger.info(f"Response Time: {duration_ms:.2f}ms")
    
    if input_tokens is not None:
        logger.info(f"Input Tokens: {input_tokens}")
    if output_tokens is not None:
        logger.info(f"Output Tokens: {output_tokens}")
    if total_tokens is not None:
        logger.info(f"Total Tokens: {total_tokens}")
    
    logger.info(f"{'='*80}\n")


def log_document_processing(
    file_name: str,
    file_size_mb: float,
    page_count: int,
    chunk_count: int,
    total_tokens: int,
    processing_time_ms: float
):
    """Log document ingestion metrics"""
    setup_logging()
    logger.info(f"\n{'='*80}")
    logger.info(f"DOCUMENT PROCESSING")
    logger.info(f"{'='*80}")
    logger.info(f"File Name: {file_name}")
    logger.info(f"File Size: {file_size_mb:.2f} MB")
    logger.info(f"Page Count: {page_count}")
    logger.info(f"Chunks Created: {chunk_count}")
    logger.info(f"Total Tokens: {total_tokens}")
    logger.info(f"Processing Time: {processing_time_ms:.2f}ms")
    logger.info(f"{'='*80}\n")


def log_error(error_type: str, error_message: str, context: Dict[str, Any] = None):
    """Log errors with context"""
    setup_logging()
    logger.error(f"\n{'='*80}")
    logger.error(f"❌ ERROR: {error_type}")
    logger.error(f"{'='*80}")
    logger.error(f"Message: {error_message}")
    
    if context:
        logger.error("Context:")
        for key, value in context.items():
            logger.error(f"  {key}: {value}")
    
    logger.error(f"{'='*80}\n")


# Initialize logging
setup_logging()
