"""
LLM Service Module
Handles language model operations using OpenAI API
"""
import os
import time
from typing import List, Dict, Any
import re

from django.conf import settings

from .logger import setup_logging, logger, log_llm_operation, log_error

setup_logging()


class LLMService:
    """Service for LLM operations using OpenAI"""
    
    def __init__(self, model_name: str = "gpt-4o", temperature: float = 0.7, api_key: str = None):
        """
        Initialize LLM service
        
        Args:
            model_name: Name of LLM model
            temperature: Sampling temperature (0.0-1.0)
            api_key: OpenAI API key
        """
        self.model_name = model_name
        # Clamp temperature for factual RAG reliability.
        self.temperature = max(0.0, min(float(temperature), 0.3))
        self.api_key = api_key or os.getenv('OPENAI_API_KEY') or settings.OPENAI_API_KEY
        
        if not self.api_key:
            raise ValueError("OPENAI_API_KEY not found in environment or settings")
        
        # Use OpenAI client directly with explicit http_client to avoid proxy issues
        import httpx
        http_client = httpx.Client()  # Create client without proxy configuration
        
        from openai import OpenAI
        self.client = OpenAI(api_key=self.api_key, http_client=http_client)
        self.model_name = model_name
        self.temperature = max(0.0, min(float(temperature), 0.3))
        
        logger.info(f" LLMService initialized with model: {model_name}")
    
    def generate_answer(
        self,
        query: str,
        context: List[str],
        source_info: List[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Generate an answer based on context
        
        Args:
            query: User's question
            context: List of relevant context chunks
            source_info: List of dicts with file_name and page_number
        
        Returns:
            Dictionary with answer, tokens, and metrics
        """
        try:
            start_time = time.time()
            
            # Build prompt
            system_prompt = self._build_system_prompt()
            cleaned_context = [self._normalize_ocr_text(c or "") for c in context]
            context_text = "\n\n".join([f"[Context {i+1}]\n{c}" for i, c in enumerate(cleaned_context)])
            
            user_message = (
                "Based on the following context, answer the question.\n\n"
                f"CONTEXT:\n{context_text}\n\n"
                f"QUESTION: {query}\n\n"
                "INSTRUCTIONS:\n"
                "1. Answer based ONLY on the provided context.\n"
                "2. Be descriptive and explain key points, assumptions, and implications in clear language.\n"
                "3. If relevant details exist, provide the best possible answer from the context, even if incomplete.\n"
                "4. Organize with short sections or bullets when useful.\n"
                "5. Use short citations like [Context 1], [Context 2] for key claims.\n"
                "6. If the question is broad, summarize first, then provide important specifics.\n"
                "7. Use exactly this fallback ONLY if no useful evidence exists at all: "
                "'The document does not contain this information.'"
            )
            
            # Prepare messages for OpenAI
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message}
            ]
            
            # Call OpenAI API directly
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=messages,
                temperature=self.temperature,
                max_tokens=2000,
                top_p=0.95
            )
            
            duration_ms = (time.time() - start_time) * 1000
            
            # Extract response
            answer = (response.choices[0].message.content or "").strip()
            if self._is_not_found_answer(answer) and cleaned_context:
                second_pass = self._generate_second_pass_answer(query, cleaned_context)
                if second_pass and not self._is_not_found_answer(second_pass):
                    answer = second_pass
                else:
                    answer = self._build_targeted_fallback_answer(query, cleaned_context)
            
            # Token estimation (actual token count from API requires additional call)
            # For now, use rough estimate
            input_tokens = self._estimate_tokens(user_message)
            output_tokens = self._estimate_tokens(answer)
            total_tokens = input_tokens + output_tokens
            
            log_llm_operation(
                operation='Generate Answer',
                model=self.model_name,
                duration_ms=duration_ms,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                total_tokens=total_tokens
            )
            
            # Build source citations
            sources = []
            if source_info:
                for source in source_info:
                    citation = f"{source.get('file_name', 'Unknown')} (p. {source.get('page_number', 'N/A')})"
                    if citation not in sources:
                        sources.append(citation)
            
            return {
                'answer': answer,
                'sources': sources,
                'input_tokens': input_tokens,
                'output_tokens': output_tokens,
                'total_tokens': total_tokens,
                'response_time_ms': duration_ms,
                'model': self.model_name,
            }
        
        except Exception as e:
            log_error(
                'LLM_GENERATION_ERROR',
                str(e),
                context={
                    'query': query[:100],
                    'context_chunks': len(context)
                }
            )
            raise
    
    def classify_query(self, query: str) -> str:
        """Classify query intent"""
        try:
            messages = [
                {"role": "system", "content": "You are a query classifier. Respond with ONE word: 'factual', 'analytical', or 'creative'."},
                {"role": "user", "content": f"Classify this query: {query}"}
            ]
            
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=messages,
                temperature=0.1,  # Lower temperature for more consistent classification
                max_tokens=10,
                top_p=0.95
            )
            return response.choices[0].message.content.strip().lower()
        
        except Exception as e:
            logger.warning(f"Query classification failed: {e}")
            return "factual"
    
    @staticmethod
    def _build_system_prompt() -> str:
        """Build system prompt for RAG"""
        return """You are a precise and thoughtful RAG assistant.

Rules:
1. Use only provided context.
2. Give helpful, reasoned, and moderately detailed answers when evidence exists.
3. Explain the reasoning based on retrieved evidence, but do not invent facts.
4. Prefer answering from partial evidence instead of returning a refusal.
5. If context truly has no relevant information, respond exactly:
   The document does not contain this information.
6. Keep the tone clear, professional, and practical.
7. Include [Context N] markers when stating facts."""

    @staticmethod
    def _is_not_found_answer(answer: str) -> bool:
        normalized = re.sub(r"\s+", " ", (answer or "").strip().lower())
        return "document does not contain this information" in normalized

    @staticmethod
    def _build_targeted_fallback_answer(query: str, context: List[str]) -> str:
        """Targeted fallback that extracts the most query-relevant clean sentences."""
        query_l = (query or "").lower()
        terms = [t for t in re.findall(r"[a-zA-Z]+|\d+(?:\.\d+)?", query_l) if len(t) > 2 or re.match(r"\d", t)]
        if not terms:
            return "The document does not contain this information."

        candidates: List[tuple[int, str, int]] = []
        for c_idx, chunk in enumerate(context[:6], start=1):
            text = " ".join((chunk or "").split())
            if not text:
                continue
            sentences = re.split(r"(?<=[.!?])\s+", text)
            for sent in sentences:
                sent_clean = sent.strip()
                if len(sent_clean) < 40:
                    continue
                score = 0
                sent_l = sent_clean.lower()
                for t in terms:
                    if t in sent_l:
                        score += 1
                if score > 0:
                    # penalize very noisy lines
                    noise = sum(1 for ch in sent_clean if not ch.isalnum() and not ch.isspace()) / max(len(sent_clean), 1)
                    if noise > 0.35:
                        score -= 1
                    candidates.append((score, sent_clean, c_idx))

        candidates.sort(key=lambda x: x[0], reverse=True)
        selected: List[str] = []
        seen = set()
        for score, sent, c_idx in candidates:
            key = sent.lower()
            if key in seen:
                continue
            seen.add(key)
            selected.append(f"- {sent[:220]} [Context {c_idx}]")
            if len(selected) >= 3:
                break

        if not selected:
            return "The document does not contain this information."
        return "Best matched evidence from the document:\n" + "\n".join(selected)

    def _generate_second_pass_answer(self, query: str, context: List[str]) -> str:
        """Second-pass synthesis that insists on best-effort grounded explanation."""
        try:
            compact_context = "\n\n".join(
                [f"[Context {i+1}] {c}" for i, c in enumerate(context[:6])]
            )
            messages = [
                {
                    "role": "system",
                    "content": (
                        "You are a grounded document QA assistant. "
                        "Use only the given context and provide the best possible explanatory answer. "
                        "If evidence is weak or partial, explicitly say so and still provide what is known."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"Question: {query}\n\n"
                        f"Context:\n{compact_context}\n\n"
                        "Return:\n"
                        "1) A short direct answer.\n"
                        "2) 2-4 bullet evidence points with [Context N] citations.\n"
                        "If nothing is relevant, return exactly: The document does not contain this information."
                    ),
                },
            ]
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=messages,
                temperature=0.0,
                max_tokens=900,
                top_p=1.0,
            )
            return (response.choices[0].message.content or "").strip()
        except Exception:
            return ""

    @staticmethod
    def _normalize_ocr_text(text: str) -> str:
        """Fix common OCR split artifacts to improve LLM readability."""
        cleaned = text or ""
        # Join broken trailing single-letter tokens: "Figur e" -> "Figure"
        cleaned = re.sub(r"\b([A-Za-z]{3,})\s+([A-Za-z])\b", r"\1\2", cleaned)
        # Remove excessive whitespace
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        return cleaned
    
    @staticmethod
    def _estimate_tokens(text: str) -> int:
        """
        Rough token estimation
        (In production, use tiktoken for accurate counts)
        """
        # Average: ~4 characters per token
        return len(text) // 4
