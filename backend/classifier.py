"""
Intent Classification Engine.

Core classification logic inspired by llm-council's multi-stage approach:
- Single model classification (fast path)
- Ensemble classification with voting (high confidence path)
- Retrieval-based classification (scalable path for many intents)
- Slot extraction for entity recognition
"""
from dataclasses import dataclass, field
from typing import Optional

from .config import (
    BANK_INTENTS,
    PRIMARY_MODEL,
    CLASSIFICATION_CONFIG,
    CLASSIFICATION_PROMPT,
    SLOT_EXTRACTION_PROMPT,
)
from .llm_client import query_model, parse_json_response
from .embeddings import (
    retrieve_candidate_intents,
    find_matching_faq,
    find_similar_faqs,
    FAQMatch,
)


@dataclass
class IntentResult:
    """Result of intent classification."""

    intent: str
    confidence: float
    reasoning: str
    alternatives: list[dict] = field(default_factory=list)
    slots: dict = field(default_factory=dict)
    priority: Optional[str] = None  # "high", "escalate", etc.
    retrieval_candidates: Optional[list] = None  # Top candidates from embedding search
    faq_match: Optional[dict] = None  # Direct FAQ match if found
    similar_faqs: Optional[list] = None  # Similar FAQs for context

    def to_dict(self) -> dict:
        return {
            "intent": self.intent,
            "confidence": self.confidence,
            "reasoning": self.reasoning,
            "alternatives": self.alternatives,
            "slots": self.slots,
            "priority": self.priority,
            "retrieval_candidates": self.retrieval_candidates,
            "faq_match": self.faq_match,
            "similar_faqs": self.similar_faqs,
        }


def build_intents_description() -> str:
    """Build formatted intent descriptions for the prompt."""
    lines = []
    for intent_key, intent_data in BANK_INTENTS.items():
        examples = ", ".join(f'"{ex}"' for ex in intent_data["examples"][:2])
        lines.append(f"- {intent_key}: {intent_data['description']}")
        lines.append(f"  Examples: {examples}")
    return "\n".join(lines)


async def classify_single(message: str) -> Optional[IntentResult]:
    """
    Classify message using a single model (fast path).

    Args:
        message: User's input message

    Returns:
        IntentResult or None if classification fails
    """
    prompt = CLASSIFICATION_PROMPT.format(
        intents_description=build_intents_description(),
        message=message,
    )

    response = await query_model(
        PRIMARY_MODEL,
        [{"role": "user", "content": prompt}],
    )

    if not response:
        return None

    parsed = parse_json_response(response["content"])
    if not parsed:
        return None

    intent_key = parsed.get("intent", "out_of_scope")

    # Get priority from intent config if defined
    priority = None
    if intent_key in BANK_INTENTS:
        priority = BANK_INTENTS[intent_key].get("priority")

    return IntentResult(
        intent=intent_key,
        confidence=float(parsed.get("confidence", 0.5)),
        reasoning=parsed.get("reasoning", ""),
        alternatives=parsed.get("alternatives", []),
        priority=priority,
    )


async def classify_with_retrieval(
    message: str,
    top_k: int = 5,
) -> Optional[IntentResult]:
    """
    Two-stage classification: retrieve candidates via embeddings, then LLM classifies.

    This scales to hundreds of intents by only sending top-k candidates to the LLM.

    Args:
        message: User's input message
        top_k: Number of candidates to retrieve

    Returns:
        IntentResult with retrieval_candidates showing the shortlist
    """
    # Stage 1: Retrieve top candidates using embeddings
    candidates = await retrieve_candidate_intents(message, top_k=top_k)

    if not candidates:
        return None

    # Build a focused prompt with only the candidate intents
    candidate_descriptions = []
    for c in candidates:
        examples = ", ".join(f'"{ex}"' for ex in c["examples"][:2])
        candidate_descriptions.append(
            f"- {c['key']}: {c['description']}\n  Examples: {examples}"
        )

    prompt = CLASSIFICATION_PROMPT.format(
        intents_description="\n".join(candidate_descriptions),
        message=message,
    )

    # Stage 2: LLM classifies from the shortlist
    response = await query_model(
        PRIMARY_MODEL,
        [{"role": "user", "content": prompt}],
    )

    if not response:
        return None

    parsed = parse_json_response(response["content"])
    if not parsed:
        return None

    intent_key = parsed.get("intent", "out_of_scope")

    # Get priority from intent config if defined
    priority = None
    if intent_key in BANK_INTENTS:
        priority = BANK_INTENTS[intent_key].get("priority")

    # Include retrieval candidates in result for transparency
    retrieval_info = [
        {"intent": c["key"], "similarity": round(c["similarity"], 3)}
        for c in candidates
    ]

    return IntentResult(
        intent=intent_key,
        confidence=float(parsed.get("confidence", 0.5)),
        reasoning=parsed.get("reasoning", ""),
        alternatives=parsed.get("alternatives", []),
        priority=priority,
        retrieval_candidates=retrieval_info,
    )


async def check_faq_match(
    message: str,
    threshold: float = 0.85,
) -> Optional[IntentResult]:
    """
    Check for direct FAQ match - bypasses LLM classification if found.

    Args:
        message: User's input message
        threshold: Minimum similarity for direct match

    Returns:
        IntentResult if FAQ match found, None otherwise
    """
    faq_match = await find_matching_faq(message, threshold=threshold)

    if not faq_match:
        return None

    # Direct FAQ match - high confidence, no LLM needed
    priority = None
    if faq_match.intent in BANK_INTENTS:
        priority = BANK_INTENTS[faq_match.intent].get("priority")

    return IntentResult(
        intent=faq_match.intent,
        confidence=faq_match.similarity,
        reasoning=f"Direct FAQ match: '{faq_match.question}'",
        priority=priority,
        faq_match={
            "faq_id": faq_match.faq_id,
            "question": faq_match.question,
            "answer": faq_match.answer,
            "similarity": round(faq_match.similarity, 3),
        },
    )


async def get_faq_context(message: str, top_k: int = 3) -> list[dict]:
    """
    Get similar FAQs to augment classification.

    Args:
        message: User's input message
        top_k: Number of FAQs to retrieve

    Returns:
        List of FAQ dicts with question, answer, intent, similarity
    """
    faqs = await find_similar_faqs(message, top_k=top_k)
    return [
        {
            "faq_id": f.faq_id,
            "question": f.question,
            "answer": f.answer,
            "intent": f.intent,
            "similarity": round(f.similarity, 3),
        }
        for f in faqs
    ]


async def extract_slots(message: str, intent: str) -> dict:
    """
    Extract slot values from the message for a given intent.

    Args:
        message: User's input message
        intent: Classified intent

    Returns:
        Dict mapping slot names to extracted values
    """
    if intent not in BANK_INTENTS:
        return {}

    slots = BANK_INTENTS[intent].get("slots", [])
    if not slots:
        return {}

    prompt = SLOT_EXTRACTION_PROMPT.format(
        intent=intent,
        message=message,
        slots=", ".join(slots),
    )

    response = await query_model(
        PRIMARY_MODEL,
        [{"role": "user", "content": prompt}],
    )

    if not response:
        return {}

    parsed = parse_json_response(response["content"])
    return parsed if parsed else {}


async def classify(
    message: str,
    use_retrieval: Optional[bool] = None,
    use_faqs: Optional[bool] = None,
    extract_slots_flag: Optional[bool] = None,
    faq_threshold: float = 0.85,
) -> IntentResult:
    """
    Main classification entry point.

    Args:
        message: User's input message
        use_retrieval: Use embedding-based retrieval for scalability
        use_faqs: Enable FAQ matching (direct match + similar FAQs)
        extract_slots_flag: Override config to extract slots
        faq_threshold: Minimum similarity for direct FAQ match

    Returns:
        IntentResult with classification and optional slots/FAQs
    """
    use_retrieval = use_retrieval if use_retrieval is not None else False
    use_faqs = use_faqs if use_faqs is not None else False
    extract_slots_flag = (
        extract_slots_flag
        if extract_slots_flag is not None
        else CLASSIFICATION_CONFIG["extract_slots"]
    )

    # Step 1: Check for direct FAQ match (if enabled)
    if use_faqs:
        faq_result = await check_faq_match(message, threshold=faq_threshold)
        if faq_result:
            # Direct FAQ match found - return immediately (no LLM call needed)
            return faq_result

    # Step 2: Classify using retrieval (scalable) or single model
    if use_retrieval:
        result = await classify_with_retrieval(message)
    else:
        result = await classify_single(message)

    # Fallback result if classification failed
    if not result:
        result = IntentResult(
            intent="out_of_scope",
            confidence=0.0,
            reasoning="Classification failed - defaulting to out_of_scope",
        )

    # Step 3: Add similar FAQs for context (if enabled)
    if use_faqs:
        result.similar_faqs = await get_faq_context(message, top_k=3)

    # Step 4: Extract slots if enabled and confidence is above threshold
    if (
        extract_slots_flag
        and result.confidence >= CLASSIFICATION_CONFIG["confidence_threshold"]
    ):
        result.slots = await extract_slots(message, result.intent)

    return result


async def classify_batch(messages: list[str]) -> list[IntentResult]:
    """
    Classify multiple messages in parallel.

    Args:
        messages: List of user messages

    Returns:
        List of IntentResults in same order as input
    """
    import asyncio

    tasks = [classify(msg) for msg in messages]
    return await asyncio.gather(*tasks)
