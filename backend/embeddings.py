"""
Embedding-based intent and FAQ retrieval for scalable classification.

Uses OpenRouter's embedding API to create vector representations of intents and FAQs,
then retrieves top-k candidates before LLM classification.
"""
import asyncio
import numpy as np
import httpx
from dataclasses import dataclass
from typing import Optional

from .config import (
    OPENROUTER_API_KEY,
    OPENROUTER_BASE_URL,
    BANK_INTENTS,
)
from .faqs import BANK_FAQS, get_faq_by_id, get_faqs_by_intent

# Embedding model - using OpenAI's ada-002 via OpenRouter
EMBEDDING_MODEL = "openai/text-embedding-3-small"


class IntentIndex:
    """
    Vector index for intent retrieval.

    Stores embeddings of intent descriptions + examples for fast similarity search.
    """

    def __init__(self):
        self.intent_keys: list[str] = []
        self.intent_texts: list[str] = []  # Text that was embedded
        self.embeddings: Optional[np.ndarray] = None
        self.is_initialized = False

    def _build_intent_text(self, intent_key: str, intent_data: dict) -> str:
        """Build searchable text for an intent."""
        examples = " | ".join(intent_data["examples"])
        return f"{intent_key}: {intent_data['description']}. Examples: {examples}"

    async def initialize(self):
        """Build the index by embedding all intents."""
        if self.is_initialized:
            return

        print("Building intent embedding index...")

        # Prepare texts to embed
        for intent_key, intent_data in BANK_INTENTS.items():
            self.intent_keys.append(intent_key)
            self.intent_texts.append(self._build_intent_text(intent_key, intent_data))

        # Get embeddings for all intents
        embeddings_list = await get_embeddings_batch(self.intent_texts)

        if embeddings_list:
            self.embeddings = np.array(embeddings_list)
            self.is_initialized = True
            print(f"Intent index built with {len(self.intent_keys)} intents")
        else:
            print("Warning: Failed to build embeddings, falling back to non-indexed mode")

    async def retrieve_top_k(self, query: str, k: int = 5) -> list[tuple[str, float]]:
        """
        Retrieve top-k most similar intents for a query.

        Args:
            query: User message to match
            k: Number of candidates to return

        Returns:
            List of (intent_key, similarity_score) tuples, sorted by similarity
        """
        if not self.is_initialized or self.embeddings is None:
            # Fallback: return all intents
            return [(key, 1.0) for key in self.intent_keys[:k]]

        # Get query embedding
        query_embeddings = await get_embeddings_batch([query])
        if not query_embeddings:
            return [(key, 1.0) for key in self.intent_keys[:k]]

        query_vec = np.array(query_embeddings[0])

        # Compute cosine similarities
        similarities = cosine_similarity(query_vec, self.embeddings)

        # Get top-k indices
        top_indices = np.argsort(similarities)[::-1][:k]

        return [
            (self.intent_keys[i], float(similarities[i]))
            for i in top_indices
        ]

    def get_intent_info(self, intent_key: str) -> Optional[dict]:
        """Get full intent data for a key."""
        return BANK_INTENTS.get(intent_key)


@dataclass
class FAQMatch:
    """Result of FAQ matching."""
    faq_id: str
    question: str
    answer: str
    intent: str
    similarity: float


class FAQIndex:
    """
    Vector index for FAQ retrieval.

    Stores embeddings of FAQ questions for direct matching and augmented classification.
    """

    def __init__(self):
        self.faq_ids: list[str] = []
        self.faq_questions: list[str] = []
        self.embeddings: Optional[np.ndarray] = None
        self.is_initialized = False

    async def initialize(self):
        """Build the index by embedding all FAQ questions."""
        if self.is_initialized:
            return

        print("Building FAQ embedding index...")

        # Prepare FAQ questions to embed
        for faq in BANK_FAQS:
            self.faq_ids.append(faq["id"])
            self.faq_questions.append(faq["question"])

        # Get embeddings for all FAQs
        embeddings_list = await get_embeddings_batch(self.faq_questions)

        if embeddings_list:
            self.embeddings = np.array(embeddings_list)
            self.is_initialized = True
            print(f"FAQ index built with {len(self.faq_ids)} FAQs")
        else:
            print("Warning: Failed to build FAQ embeddings")

    async def find_similar(
        self,
        query: str,
        top_k: int = 3,
        threshold: float = 0.0,
    ) -> list[FAQMatch]:
        """
        Find FAQs similar to a query.

        Args:
            query: User message to match
            top_k: Number of results to return
            threshold: Minimum similarity threshold

        Returns:
            List of FAQMatch objects sorted by similarity
        """
        if not self.is_initialized or self.embeddings is None:
            return []

        # Get query embedding
        query_embeddings = await get_embeddings_batch([query])
        if not query_embeddings:
            return []

        query_vec = np.array(query_embeddings[0])

        # Compute cosine similarities
        similarities = cosine_similarity(query_vec, self.embeddings)

        # Get top-k indices above threshold
        top_indices = np.argsort(similarities)[::-1][:top_k]

        results = []
        for i in top_indices:
            sim = float(similarities[i])
            if sim < threshold:
                continue

            faq = get_faq_by_id(self.faq_ids[i])
            if faq:
                results.append(FAQMatch(
                    faq_id=faq["id"],
                    question=faq["question"],
                    answer=faq["answer"],
                    intent=faq["intent"],
                    similarity=sim,
                ))

        return results

    async def find_best_match(
        self,
        query: str,
        threshold: float = 0.85,
    ) -> Optional[FAQMatch]:
        """
        Find the best FAQ match if similarity exceeds threshold.

        Used for direct FAQ answering without LLM classification.

        Args:
            query: User message
            threshold: Minimum similarity for a direct match

        Returns:
            FAQMatch if found above threshold, None otherwise
        """
        matches = await self.find_similar(query, top_k=1, threshold=threshold)
        return matches[0] if matches else None


def cosine_similarity(vec: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Compute cosine similarity between a vector and each row of a matrix."""
    # Normalize
    vec_norm = vec / (np.linalg.norm(vec) + 1e-9)
    matrix_norms = np.linalg.norm(matrix, axis=1, keepdims=True) + 1e-9
    matrix_normalized = matrix / matrix_norms

    # Dot product gives cosine similarity for normalized vectors
    return np.dot(matrix_normalized, vec_norm)


async def get_embeddings_batch(texts: list[str]) -> Optional[list[list[float]]]:
    """
    Get embeddings for a batch of texts.

    Args:
        texts: List of strings to embed

    Returns:
        List of embedding vectors, or None on failure
    """
    if not OPENROUTER_API_KEY:
        print("Warning: OPENROUTER_API_KEY not set, embeddings unavailable")
        return None

    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type": "application/json",
    }

    payload = {
        "model": EMBEDDING_MODEL,
        "input": texts,
    }

    async with httpx.AsyncClient() as client:
        try:
            response = await client.post(
                f"{OPENROUTER_BASE_URL}/embeddings",
                headers=headers,
                json=payload,
                timeout=60,
            )
            response.raise_for_status()
            data = response.json()

            # Sort by index to ensure correct order
            embeddings_data = sorted(data["data"], key=lambda x: x["index"])
            return [item["embedding"] for item in embeddings_data]

        except Exception as e:
            print(f"Embedding error: {e}")
            return None


# Global index instance
_intent_index: Optional[IntentIndex] = None


async def get_intent_index() -> IntentIndex:
    """Get or create the global intent index."""
    global _intent_index
    if _intent_index is None:
        _intent_index = IntentIndex()
        await _intent_index.initialize()
    return _intent_index


async def retrieve_candidate_intents(
    message: str,
    top_k: int = 5,
) -> list[dict]:
    """
    Retrieve top candidate intents for a message.

    Args:
        message: User message
        top_k: Number of candidates

    Returns:
        List of intent dicts with keys: key, description, examples, similarity
    """
    index = await get_intent_index()
    candidates = await index.retrieve_top_k(message, k=top_k)

    results = []
    for intent_key, similarity in candidates:
        intent_data = index.get_intent_info(intent_key)
        if intent_data:
            results.append({
                "key": intent_key,
                "description": intent_data["description"],
                "examples": intent_data["examples"],
                "slots": intent_data.get("slots", []),
                "priority": intent_data.get("priority"),
                "similarity": similarity,
            })

    return results


# Global FAQ index instance
_faq_index: Optional[FAQIndex] = None


async def get_faq_index() -> FAQIndex:
    """Get or create the global FAQ index."""
    global _faq_index
    if _faq_index is None:
        _faq_index = FAQIndex()
        await _faq_index.initialize()
    return _faq_index


async def find_matching_faq(
    message: str,
    threshold: float = 0.85,
) -> Optional[FAQMatch]:
    """
    Find a direct FAQ match for a message.

    Args:
        message: User message
        threshold: Minimum similarity for direct match (default 0.85)

    Returns:
        FAQMatch if found, None otherwise
    """
    index = await get_faq_index()
    return await index.find_best_match(message, threshold=threshold)


async def find_similar_faqs(
    message: str,
    top_k: int = 3,
) -> list[FAQMatch]:
    """
    Find similar FAQs for a message.

    Args:
        message: User message
        top_k: Number of FAQs to return

    Returns:
        List of FAQMatch objects
    """
    index = await get_faq_index()
    return await index.find_similar(message, top_k=top_k)


async def get_faqs_for_intents(intent_keys: list[str]) -> list[dict]:
    """
    Get FAQs associated with specific intents.

    Useful for augmenting classification with relevant FAQ context.

    Args:
        intent_keys: List of intent keys

    Returns:
        List of FAQ dicts
    """
    faqs = []
    for intent in intent_keys:
        faqs.extend(get_faqs_by_intent(intent))
    return faqs
