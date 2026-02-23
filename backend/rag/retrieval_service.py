"""
Retrieval Service Module
Orchestrates retrieval using hybrid search with figure-aware enhancements
"""
import time
import re
from typing import Any, Dict, List, Tuple

from core.models import DocumentChunk
from django.db.models import Q

from .figure_detector import FigureTableDetector
from .hybrid_search import HybridSearchService
from .logger import log_error, logger, setup_logging

setup_logging()


class RetrievalService:
    """Advanced retrieval service with figure/table awareness."""

    def __init__(self, qdrant_url: str = None, collection_name: str = None):
        self.hybrid_search = HybridSearchService(qdrant_url, collection_name)
        self.figure_detector = FigureTableDetector()
        logger.info("RetrievalService initialized")

    def retrieve(
        self,
        query: str,
        top_k: int = 2,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """Retrieve relevant chunks with figure/table-aware strategy."""
        try:
            start_time = time.time()

            query_type, is_special, referenced_element = self.figure_detector.classify_query(query)

            expanded_top_k = top_k
            if is_special:
                expanded_top_k = max(top_k * 8, 40)

            results, metrics = self.hybrid_search.hybrid_search(
                query=query,
                top_k=expanded_top_k,
            )

            if is_special and referenced_element:
                results = self._handle_figure_table_query(
                    query=query,
                    referenced_element=referenced_element,
                    initial_results=results,
                    top_k=top_k,
                )

            if results:
                results = self._expand_with_adjacent_chunks(results, top_k=top_k)
                results = self._augment_definition_query_results(query, results, top_k=top_k)
                results = sorted(
                    results,
                    key=lambda r: (r.get("combined_score", 0), r.get("overlap_score", 0)),
                    reverse=True,
                )

            output_results = []
            seen_chunks = set()

            for result in results:
                chunk_key = (result.get("file_name", "unknown"), result.get("chunk_index", 0))
                if chunk_key in seen_chunks:
                    continue
                seen_chunks.add(chunk_key)

                output_results.append(
                    {
                        "chunk_id": result.get("chunk_id", "unknown"),
                        "content": result.get("content", ""),
                        "file_name": result.get("file_name", "unknown"),
                        "page_number": result.get("page_number", 0),
                        "chunk_index": result.get("chunk_index", 0),
                        "combined_score": result.get("combined_score", 0),
                        "overlap_score": result.get("overlap_score", 0),
                        "contains_figure": result.get("contains_figure", False),
                        "contains_table": result.get("contains_table", False),
                        "figure_references": result.get("figure_references", []),
                        "table_references": result.get("table_references", []),
                    }
                )

                if len(output_results) >= top_k:
                    break

            retrieval_time_ms = (time.time() - start_time) * 1000
            metadata = {
                "query_type": query_type,
                "is_special_query": is_special,
                "referenced_element": referenced_element,
                "total_results": len(output_results),
                "retrieval_time_ms": retrieval_time_ms,
                "dense_results_count": metrics["dense_results_count"],
                "sparse_results_count": metrics["sparse_results_count"],
            }
            return output_results, metadata

        except Exception as e:
            log_error("RETRIEVAL_ERROR", str(e), context={"query": query[:100]})
            raise

    def _handle_figure_table_query(
        self,
        query: str,
        referenced_element: str,
        initial_results: List[Dict[str, Any]],
        top_k: int = 5,
    ) -> List[Dict[str, Any]]:
        """Strict matching for explicit figure/table queries."""
        logger.info("=" * 80)
        logger.info("FIGURE/TABLE SPECIFIC RETRIEVAL")
        logger.info("=" * 80)
        logger.info(f"Looking for: {referenced_element}")

        relevant_chunks: List[Dict[str, Any]] = []
        for result in initial_results:
            if self._contains_reference(result, referenced_element):
                relevant_chunks.append(result)
                logger.info(
                    f"Found relevant chunk: {result.get('file_name', 'unknown')} "
                    f"(p. {result.get('page_number', 0)})"
                )

        if not relevant_chunks:
            ref_number = referenced_element.split()[-1]
            logger.warning(
                "No direct figure/table reference in initial retrieval. "
                f"Trying DB fallback for reference {ref_number}."
            )

            db_candidates = (
                DocumentChunk.objects.select_related("document")
                .filter(
                    Q(content__icontains=ref_number)
                    & (
                        Q(content__iregex=r"(figure|fig\\.|fig|table|tbl\\.|tbl)")
                        | Q(contains_figure=True)
                        | Q(contains_table=True)
                    )
                )
                .values(
                    "embedding_vector_id",
                    "content",
                    "page_number",
                    "chunk_index",
                    "contains_figure",
                    "contains_table",
                    "figure_references",
                    "table_references",
                    "document__name",
                )[: max(10, top_k * 2)]
            )

            fallback_results: List[Dict[str, Any]] = []
            for c in db_candidates:
                fallback_results.append(
                    {
                        "chunk_id": str(c.get("embedding_vector_id", "unknown")),
                        "content": c.get("content", ""),
                        "file_name": c.get("document__name", "unknown"),
                        "page_number": c.get("page_number", 0),
                        "chunk_index": c.get("chunk_index", 0),
                        "combined_score": 0.5,
                        "overlap_score": 0.5,
                        "contains_figure": c.get("contains_figure", False),
                        "contains_table": c.get("contains_table", False),
                        "figure_references": c.get("figure_references", []),
                        "table_references": c.get("table_references", []),
                    }
                )
            return fallback_results[:top_k]

        return relevant_chunks[:top_k]

    @staticmethod
    def _contains_reference(result: Dict[str, Any], reference: str) -> bool:
        """Check if result contains reference to figure/table."""
        ref_number = reference.split()[-1]
        ref_number_norm = ref_number.replace(" ", "").lower()

        content = (result.get("content") or "").lower()
        if ref_number.lower() in content:
            return True
        if (
            f"figure {ref_number_norm}" in content
            or f"fig {ref_number_norm}" in content
            or f"fig. {ref_number_norm}" in content
            or f"table {ref_number_norm}" in content
        ):
            return True

        figure_matches = any(
            ref_number_norm in str(fig).lower().replace(" ", "")
            for fig in result.get("figure_references", [])
        )
        table_matches = any(
            ref_number_norm in str(tbl).lower().replace(" ", "")
            for tbl in result.get("table_references", [])
        )
        return figure_matches or table_matches

    def _expand_with_adjacent_chunks(
        self,
        initial_results: List[Dict[str, Any]],
        top_k: int,
    ) -> List[Dict[str, Any]]:
        """Expand top chunks with +/-1 neighbors from DB."""
        expanded: List[Dict[str, Any]] = list(initial_results)
        seeds = initial_results[: max(2, min(4, top_k))]

        for seed in seeds:
            file_name = seed.get("file_name")
            chunk_index = seed.get("chunk_index")
            if file_name is None or chunk_index is None:
                continue

            neighbors = (
                DocumentChunk.objects.select_related("document")
                .filter(document__name=file_name, chunk_index__in=[chunk_index - 1, chunk_index + 1])
                .values(
                    "embedding_vector_id",
                    "content",
                    "page_number",
                    "chunk_index",
                    "contains_figure",
                    "contains_table",
                    "figure_references",
                    "table_references",
                )
            )
            for n in neighbors:
                expanded.append(
                    {
                        "chunk_id": str(n.get("embedding_vector_id", "unknown")),
                        "content": n.get("content", ""),
                        "file_name": file_name,
                        "page_number": n.get("page_number", 0),
                        "chunk_index": n.get("chunk_index", 0),
                        "combined_score": seed.get("combined_score", 0) * 0.85,
                        "overlap_score": seed.get("overlap_score", 0) * 0.9,
                        "contains_figure": n.get("contains_figure", False),
                        "contains_table": n.get("contains_table", False),
                        "figure_references": n.get("figure_references", []),
                        "table_references": n.get("table_references", []),
                    }
                )

        return expanded

    def _augment_definition_query_results(
        self,
        query: str,
        results: List[Dict[str, Any]],
        top_k: int,
    ) -> List[Dict[str, Any]]:
        """For 'what is ...' queries, include intro-page chunks likely containing definitions."""
        query_l = (query or "").lower().strip()
        m = re.search(r"\bwhat\s+is\s+(.+?)(?:\?|$)", query_l)
        if not m:
            return results

        subject = m.group(1).strip()
        subject_terms = [t for t in re.findall(r"[a-zA-Z]+|\d+(?:\.\d+)?", subject) if len(t) > 2]
        if not subject_terms:
            return results

        q_filter = Q(page_number__lte=60)
        term_filter = Q()
        for t in subject_terms[:4]:
            term_filter |= Q(content__icontains=t)
        q_filter &= term_filter

        intro_chunks = (
            DocumentChunk.objects.select_related("document")
            .filter(q_filter)
            .values(
                "embedding_vector_id",
                "content",
                "page_number",
                "chunk_index",
                "contains_figure",
                "contains_table",
                "figure_references",
                "table_references",
                "document__name",
            )[: max(8, top_k * 2)]
        )

        augmented = list(results)
        for c in intro_chunks:
            augmented.append(
                {
                    "chunk_id": str(c.get("embedding_vector_id", "unknown")),
                    "content": c.get("content", ""),
                    "file_name": c.get("document__name", "unknown"),
                    "page_number": c.get("page_number", 0),
                    "chunk_index": c.get("chunk_index", 0),
                    "combined_score": 0.6,
                    "overlap_score": 0.35,
                    "contains_figure": c.get("contains_figure", False),
                    "contains_table": c.get("contains_table", False),
                    "figure_references": c.get("figure_references", []),
                    "table_references": c.get("table_references", []),
                }
            )
        return augmented
