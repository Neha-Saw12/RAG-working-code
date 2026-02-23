"""
PDF Processing Module
Handles PDF extraction, text splitting, and metadata enrichment
"""
import io
import os
import time
from typing import Any, Dict, List, Tuple

from django.conf import settings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .figure_detector import FigureTableDetector
from .logger import log_document_processing, log_error, logger, setup_logging

setup_logging()


class PDFProcessor:
    """Processes PDF documents and creates chunks with metadata."""

    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        ocr_enabled: bool = None,
        tesseract_cmd: str = None,
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.ocr_enabled = (
            settings.RAG_CONFIG.get("OCR_ENABLED", True)
            if ocr_enabled is None
            else ocr_enabled
        )
        self.tesseract_cmd = (
            settings.RAG_CONFIG.get("TESSERACT_CMD", "").strip()
            if tesseract_cmd is None
            else (tesseract_cmd or "").strip()
        )

        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        self.figure_detector = FigureTableDetector()
        self._ocr_runtime_available = self._configure_ocr_runtime()

        logger.info(
            "PDFProcessor initialized "
            f"(chunk_size={chunk_size}, overlap={chunk_overlap}, "
            f"ocr_enabled={self.ocr_enabled and self._ocr_runtime_available})"
        )

    def process_pdf(self, file_path: str) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """Process a PDF and return chunk-level and document-level metadata."""
        start_time = time.time()

        try:
            logger.info(f"\n{'=' * 80}")
            logger.info(f"Processing PDF: {os.path.basename(file_path)}")
            logger.info(f"{'=' * 80}")

            try:
                import fitz
            except ModuleNotFoundError:
                logger.warning(
                    "PyMuPDF not installed; falling back to text-only extraction without OCR."
                )
                return self._process_with_pypdfloader(file_path, start_time)

            pdf = fitz.open(file_path)
            file_size_mb = os.path.getsize(file_path) / (1024 * 1024)
            page_count = pdf.page_count
            logger.info(f"Pages loaded: {page_count}")

            pages_data = self._extract_pages_with_ocr(pdf)
            full_text = "\n".join([p["text"] for p in pages_data if p["text"]])
            total_token_count = self._estimate_token_count(full_text)

            processed_chunks: List[Dict[str, Any]] = []
            chunk_idx = 0

            for page_data in pages_data:
                page_text = page_data["text"].strip()
                if not page_text:
                    continue

                for chunk_text in self.text_splitter.split_text(page_text):
                    references = self.figure_detector.detect_references(chunk_text)
                    figure_refs = references.get("figures", [])
                    table_refs = references.get("tables", [])

                    processed_chunks.append(
                        {
                            "chunk_index": chunk_idx,
                            "content": chunk_text,
                            "page_number": page_data["page_number"],
                            "token_count": self._estimate_token_count(chunk_text),
                            "contains_figure": len(figure_refs) > 0,
                            "contains_table": len(table_refs) > 0,
                            "figure_references": figure_refs,
                            "table_references": table_refs,
                            "file_name": os.path.basename(file_path),
                        }
                    )
                    chunk_idx += 1

            if not processed_chunks:
                raise ValueError("No extractable text found in the PDF (including OCR).")

            processing_time_ms = (time.time() - start_time) * 1000
            log_document_processing(
                file_name=os.path.basename(file_path),
                file_size_mb=file_size_mb,
                page_count=page_count,
                chunk_count=len(processed_chunks),
                total_tokens=total_token_count,
                processing_time_ms=processing_time_ms,
            )

            ocr_pages = sum(1 for p in pages_data if p["ocr_chars"] > 0)
            ocr_chars_total = sum(p["ocr_chars"] for p in pages_data)

            doc_metadata = {
                "file_name": os.path.basename(file_path),
                "file_path": file_path,
                "file_size_bytes": os.path.getsize(file_path),
                "file_size_mb": file_size_mb,
                "page_count": page_count,
                "chunk_count": len(processed_chunks),
                "total_tokens": total_token_count,
                "processing_time_ms": processing_time_ms,
                "figure_count": sum(1 for c in processed_chunks if c["contains_figure"]),
                "table_count": sum(1 for c in processed_chunks if c["contains_table"]),
                "ocr_enabled": self.ocr_enabled and self._ocr_runtime_available,
                "ocr_pages": ocr_pages,
                "ocr_chars": ocr_chars_total,
            }

            return processed_chunks, doc_metadata

        except Exception as e:
            error_time_ms = (time.time() - start_time) * 1000
            log_error(
                "PDF_PROCESSING_ERROR",
                str(e),
                context={"file_path": file_path, "processing_time_ms": error_time_ms},
            )
            raise

    def _process_with_pypdfloader(
        self,
        file_path: str,
        start_time: float,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """Fallback extraction path when PyMuPDF is unavailable."""
        from langchain_community.document_loaders import PyPDFLoader

        loader = PyPDFLoader(file_path)
        docs = loader.load()

        file_size_mb = os.path.getsize(file_path) / (1024 * 1024)
        page_count = len(docs)
        full_text = "\n".join([doc.page_content for doc in docs])
        total_token_count = self._estimate_token_count(full_text)

        processed_chunks: List[Dict[str, Any]] = []
        chunk_idx = 0
        for page_num, doc in enumerate(docs, start=1):
            page_text = (doc.page_content or "").strip()
            if not page_text:
                continue
            for chunk_text in self.text_splitter.split_text(page_text):
                references = self.figure_detector.detect_references(chunk_text)
                figure_refs = references.get("figures", [])
                table_refs = references.get("tables", [])
                processed_chunks.append(
                    {
                        "chunk_index": chunk_idx,
                        "content": chunk_text,
                        "page_number": page_num,
                        "token_count": self._estimate_token_count(chunk_text),
                        "contains_figure": len(figure_refs) > 0,
                        "contains_table": len(table_refs) > 0,
                        "figure_references": figure_refs,
                        "table_references": table_refs,
                        "file_name": os.path.basename(file_path),
                    }
                )
                chunk_idx += 1

        if not processed_chunks:
            raise ValueError("No extractable text found in the PDF.")

        processing_time_ms = (time.time() - start_time) * 1000
        log_document_processing(
            file_name=os.path.basename(file_path),
            file_size_mb=file_size_mb,
            page_count=page_count,
            chunk_count=len(processed_chunks),
            total_tokens=total_token_count,
            processing_time_ms=processing_time_ms,
        )

        doc_metadata = {
            "file_name": os.path.basename(file_path),
            "file_path": file_path,
            "file_size_bytes": os.path.getsize(file_path),
            "file_size_mb": file_size_mb,
            "page_count": page_count,
            "chunk_count": len(processed_chunks),
            "total_tokens": total_token_count,
            "processing_time_ms": processing_time_ms,
            "figure_count": sum(1 for c in processed_chunks if c["contains_figure"]),
            "table_count": sum(1 for c in processed_chunks if c["contains_table"]),
            "ocr_enabled": False,
            "ocr_pages": 0,
            "ocr_chars": 0,
        }
        return processed_chunks, doc_metadata

    @staticmethod
    def _estimate_token_count(text: str) -> int:
        # Rough approximation: 4 chars ~= 1 token
        return len(text) // 4

    def _configure_ocr_runtime(self) -> bool:
        """Configure pytesseract runtime if available."""
        if not self.ocr_enabled:
            return False

        try:
            import pytesseract

            if self.tesseract_cmd:
                pytesseract.pytesseract.tesseract_cmd = self.tesseract_cmd
            _ = pytesseract.get_tesseract_version()
            return True
        except Exception as exc:
            logger.warning(f"OCR disabled at runtime: {exc}")
            return False

    def _extract_pages_with_ocr(self, pdf) -> List[Dict[str, Any]]:
        """Extract text page-by-page and augment with OCR text from images."""
        pages = []
        for idx in range(pdf.page_count):
            page = pdf.load_page(idx)
            native_text = page.get_text("text") or ""
            ocr_text = ""

            if self.ocr_enabled and self._ocr_runtime_available:
                ocr_text = self._extract_ocr_text_from_page_images(pdf, page)

            merged_text = native_text.strip()
            ocr_text = ocr_text.strip()
            if ocr_text:
                merged_text = f"{merged_text}\n\n[OCR]\n{ocr_text}" if merged_text else ocr_text

            pages.append(
                {
                    "page_number": idx + 1,
                    "text": merged_text,
                    "ocr_chars": len(ocr_text),
                }
            )
        return pages

    @staticmethod
    def _pixmap_to_pil_image(pix):
        from PIL import Image

        mode = "RGBA" if pix.alpha else "RGB"
        return Image.frombytes(mode, [pix.width, pix.height], pix.samples)

    def _extract_ocr_text_from_page_images(self, pdf, page) -> str:
        """Run OCR on embedded images in one page."""
        try:
            import fitz
            import pytesseract
            from PIL import Image
        except Exception:
            return ""

        ocr_parts = []
        for img in page.get_images(full=True):
            xref = img[0]
            try:
                image_bytes = pdf.extract_image(xref).get("image")
                pil_image = None

                if image_bytes:
                    pil_image = Image.open(io.BytesIO(image_bytes))
                else:
                    pix = fitz.Pixmap(pdf, xref)
                    if pix.n > 4:
                        pix = fitz.Pixmap(fitz.csRGB, pix)
                    pil_image = self._pixmap_to_pil_image(pix)

                if pil_image:
                    text = pytesseract.image_to_string(pil_image)
                    if text and text.strip():
                        ocr_parts.append(text.strip())
            except Exception:
                continue

        return "\n".join(ocr_parts)

    def validate_pdf(self, file_path: str) -> Tuple[bool, str]:
        """Validate PDF file."""
        try:
            if not os.path.exists(file_path):
                return False, "File does not exist"

            if not file_path.lower().endswith(".pdf"):
                return False, "File is not a PDF"

            file_size_mb = os.path.getsize(file_path) / (1024 * 1024)
            if file_size_mb > 100:
                return False, f"File too large ({file_size_mb:.2f} MB, max 100 MB)"

            try:
                import fitz

                pdf = fitz.open(file_path)
                if pdf.page_count <= 0:
                    return False, "PDF is empty or cannot be read"
            except ModuleNotFoundError:
                from langchain_community.document_loaders import PyPDFLoader

                docs = PyPDFLoader(file_path).load()
                if not docs:
                    return False, "PDF is empty or cannot be read"

            return True, "PDF is valid"

        except Exception as e:
            return False, f"PDF validation error: {str(e)}"
