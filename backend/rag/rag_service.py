"""
Simple RAG Service with OCR Support.
Uses PyMuPDF + Tesseract OCR for PDF extraction and Qdrant for vector search.
"""

import io
import os
import re
from typing import Dict, List, Optional

from django.conf import settings
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from qdrant_client import QdrantClient
from qdrant_client.http import models

from .logger import logger, setup_logging

setup_logging()

try:
    import fitz  # PyMuPDF
except Exception:  # pragma: no cover - optional dependency
    fitz = None

try:
    from PIL import Image
except Exception:  # pragma: no cover - optional dependency
    Image = None

try:
    import pytesseract

    _tesseract_paths = [
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
        r"C:\Tesseract-OCR\tesseract.exe",
    ]
    for _path in _tesseract_paths:
        if os.path.exists(_path):
            pytesseract.pytesseract.tesseract_cmd = _path
            break
    HAS_OCR = True
except Exception:  # pragma: no cover - optional dependency
    HAS_OCR = False


class RAGService:
    """Simple RAG with OCR and Qdrant."""

    COLLECTION_PREFIX = "kb_"

    def __init__(self):
        self._setup_components()
        self._connect_qdrant()
        self.current_collection: Optional[str] = None
        self.all_chunks: Dict[str, List[str]] = {}

    def _setup_components(self):
        self.embeddings = OpenAIEmbeddings(
            api_key=settings.OPENAI_API_KEY,
            model=settings.RAG_CONFIG.get("EMBEDDINGS_MODEL", "text-embedding-3-small"),
        )
        self.llm = ChatOpenAI(
            api_key=settings.OPENAI_API_KEY,
            model=settings.RAG_CONFIG.get("LLM_MODEL", "gpt-4o-mini"),
            temperature=0.2,
            max_tokens=2000,
        )
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.RAG_CONFIG.get("CHUNK_SIZE", 1000),
            chunk_overlap=settings.RAG_CONFIG.get("CHUNK_OVERLAP", 200),
        )
        self.prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "You are a document assistant. Answer ONLY from context. "
                    "Be detailed and practical. Include figures, tables, numbers, and equations when present. "
                    "If truly absent, say: 'I couldn't find this in the document.'",
                ),
                ("user", "Context:\n{context}\n\nQuestion: {question}"),
            ]
        )

    def _connect_qdrant(self):
        qdrant_url = settings.RAG_CONFIG.get("QDRANT_URL", "http://localhost:6333")
        self.client = QdrantClient(url=qdrant_url, timeout=30)
        self.collection_name = settings.RAG_CONFIG.get("QDRANT_COLLECTION_NAME", "documents")

    @staticmethod
    def _sanitize_name(name: str) -> str:
        name = re.sub(r"\.[^.]+$", "", name)
        name = re.sub(r"[^a-zA-Z0-9_]", "_", name)
        if name and name[0].isdigit():
            name = "doc_" + name
        return f"{RAGService.COLLECTION_PREFIX}{name}"[:64]

    @staticmethod
    def _ocr_image(image) -> str:
        if not HAS_OCR or Image is None:
            return ""
        try:
            text = pytesseract.image_to_string(image)
            return (text or "").strip()
        except Exception as exc:
            logger.warning(f"OCR image error: {exc}")
            return ""

    def _extract_pdf(self, file_path: str) -> str:
        if fitz is None:
            raise RuntimeError("PyMuPDF (fitz) is not installed")

        doc = fitz.open(file_path)
        all_text: List[str] = []

        for page_num, page in enumerate(doc):
            page_text: List[str] = []

            text = page.get_text("text") or ""
            if text.strip():
                page_text.append(text)

            blocks = page.get_text("dict").get("blocks", [])
            for block in blocks:
                for line in block.get("lines", []):
                    for span in line.get("spans", []):
                        span_text = (span.get("text") or "").strip()
                        if span_text and span_text not in text:
                            page_text.append(span_text)

            if HAS_OCR and Image is not None:
                for img_index, img in enumerate(page.get_images(full=True)):
                    try:
                        xref = img[0]
                        base_image = doc.extract_image(xref)
                        image_bytes = base_image.get("image")
                        if not image_bytes:
                            continue
                        pil_image = Image.open(io.BytesIO(image_bytes))
                        ocr_text = self._ocr_image(pil_image)
                        if ocr_text:
                            page_text.append(f"[Image OCR] {ocr_text}")
                            logger.debug(f"OCR page={page_num + 1} image={img_index + 1}")
                    except Exception as exc:
                        logger.debug(f"OCR page {page_num + 1} image error: {exc}")

            combined = "\n".join(page_text)
            all_text.append(f"[Page {page_num + 1}]\n{combined}")

        doc.close()
        return "\n\n".join(all_text)

    def list_collections(self) -> List[Dict]:
        output: List[Dict] = []
        for coll in self.client.get_collections().collections:
            name = coll.name
            if name.startswith(self.COLLECTION_PREFIX):
                display = name[len(self.COLLECTION_PREFIX) :].replace("_", " ")
                output.append(
                    {
                        "id": name,
                        "name": display,
                        "is_selected": name == self.current_collection,
                    }
                )
        return output

    def select_collection(self, collection_name: str) -> bool:
        try:
            self.client.get_collection(collection_name)
        except Exception:
            return False

        self.current_collection = collection_name
        if collection_name not in self.all_chunks:
            chunks: List[str] = []
            offset = None
            while True:
                points, offset = self.client.scroll(
                    collection_name=collection_name,
                    limit=256,
                    with_payload=True,
                    with_vectors=False,
                    offset=offset,
                )
                if not points:
                    break
                for point in points:
                    payload = point.payload or {}
                    text = payload.get("text", "")
                    if text:
                        chunks.append(text)
                if offset is None:
                    break
            self.all_chunks[collection_name] = chunks
        return True

    def create_collection_from_file(self, file_path: str, filename: str) -> str:
        collection_name = self._sanitize_name(filename)
        logger.info(f"Create collection: {collection_name}")

        if file_path.lower().endswith(".pdf"):
            full_text = self._extract_pdf(file_path)
        else:
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                full_text = f.read()

        docs = [Document(page_content=full_text)]
        chunks = self.text_splitter.split_documents(docs)
        chunk_texts = [c.page_content for c in chunks if c.page_content.strip()]
        self.all_chunks[collection_name] = chunk_texts

        embeddings = self.embeddings.embed_documents(chunk_texts)
        vector_size = len(embeddings[0]) if embeddings else 1536

        if self._collection_exists(collection_name):
            self.client.delete_collection(collection_name)

        self.client.create_collection(
            collection_name=collection_name,
            vectors_config=models.VectorParams(
                size=vector_size,
                distance=models.Distance.COSINE,
            ),
        )

        points = []
        for idx, (text, vector) in enumerate(zip(chunk_texts, embeddings)):
            points.append(
                models.PointStruct(
                    id=idx + 1,
                    vector=vector,
                    payload={"text": text, "chunk_index": idx},
                )
            )
        if points:
            self.client.upsert(collection_name=collection_name, points=points)

        self.current_collection = collection_name
        return collection_name

    def _collection_exists(self, collection_name: str) -> bool:
        try:
            self.client.get_collection(collection_name)
            return True
        except Exception:
            return False

    def delete_collection(self, collection_name: str) -> bool:
        if not self._collection_exists(collection_name):
            return False
        self.client.delete_collection(collection_name)
        self.all_chunks.pop(collection_name, None)
        if self.current_collection == collection_name:
            self.current_collection = None
        return True

    @staticmethod
    def _keyword_search(query: str, chunks: List[str]) -> List[str]:
        query_lower = query.lower().strip()
        numbers = re.findall(r"\d+(?:\.\d+)?", query_lower)
        fig_patterns = re.findall(r"(?:figure|fig\.?|table|tab\.?)\s*(\d+(?:\.\d+)?)", query_lower)

        scored: List[tuple[int, str]] = []
        for chunk in chunks:
            chunk_lower = chunk.lower()
            if query_lower and query_lower in chunk_lower:
                scored.append((100, chunk))
                continue

            score = 0
            for fig_num in fig_patterns:
                if re.search(rf"(?:figure|fig\.?|table|tab\.?)\s*{re.escape(fig_num)}\b", chunk_lower):
                    score += 80
            for num in numbers:
                if num in chunk_lower:
                    score += 25
            if any(w in chunk_lower for w in ["figure", "fig", "table", "tab"]):
                score += 10

            if score > 0:
                scored.append((score, chunk))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [chunk for _, chunk in scored[:15]]

    def ask(self, query: str) -> dict:
        if not self.current_collection:
            return {"answer": "Please select a collection.", "sources": []}

        if query.lower().strip() in ["hi", "hello", "hey", "whatsup", "what's up"]:
            return {"answer": "Hello! How may I help you today?", "sources": []}

        try:
            keyword_results = self._keyword_search(
                query,
                self.all_chunks.get(self.current_collection, []),
            )

            query_vec = self.embeddings.embed_query(query)
            semantic_points = self.client.search(
                collection_name=self.current_collection,
                query_vector=query_vec,
                limit=15,
                with_payload=True,
                with_vectors=False,
            )
            semantic_results = [
                (point.payload or {}).get("text", "")
                for point in semantic_points
                if (point.payload or {}).get("text")
            ]

            combined: List[str] = []
            seen = set()
            for chunk in keyword_results + semantic_results:
                if chunk and chunk not in seen:
                    combined.append(chunk)
                    seen.add(chunk)

            if not combined:
                return {"answer": "I couldn't find this in the document.", "sources": []}

            context_chunks = combined[:20]
            context = "\n\n---\n\n".join(context_chunks)
            messages = self.prompt.format_messages(context=context, question=query)
            response = self.llm.invoke(messages)

            return {"answer": response.content, "sources": context_chunks}
        except Exception as exc:
            logger.exception(f"RAG ask error: {exc}")
            return {"answer": f"Error: {exc}", "sources": []}

    def clear_all_collections(self):
        for coll in self.client.get_collections().collections:
            name = coll.name
            if name.startswith(self.COLLECTION_PREFIX):
                self.client.delete_collection(name)
        self.all_chunks = {}
        self.current_collection = None


_rag_service: Optional[RAGService] = None


def get_rag_service() -> RAGService:
    global _rag_service
    if _rag_service is None:
        _rag_service = RAGService()
    return _rag_service


def reset_rag_service():
    global _rag_service
    _rag_service = None

