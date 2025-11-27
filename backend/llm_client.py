"""
LLM Client for intent classification.

Adapted from llm-council's openrouter.py - provides async API calls to multiple models.
"""
import asyncio
import httpx
import json
from typing import Optional

from .config import (
    OPENROUTER_API_KEY,
    OPENROUTER_BASE_URL,
    CLASSIFICATION_CONFIG,
)


async def query_model(
    model: str,
    messages: list[dict],
    timeout: Optional[int] = None,
) -> Optional[dict]:
    """
    Query a single model via OpenRouter API.

    Args:
        model: OpenRouter model ID (e.g., "anthropic/claude-sonnet-4")
        messages: List of message dicts with "role" and "content"
        timeout: Request timeout in seconds

    Returns:
        Response content as string, or None on failure
    """
    if not OPENROUTER_API_KEY:
        raise ValueError("OPENROUTER_API_KEY not set in environment")

    timeout = timeout or CLASSIFICATION_CONFIG["timeout"]

    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://bank-intent-classifier.local",
    }

    payload = {
        "model": model,
        "messages": messages,
        "temperature": 0.1,  # Low temperature for consistent classification
        "max_tokens": 500,
    }

    async with httpx.AsyncClient() as client:
        try:
            response = await client.post(
                f"{OPENROUTER_BASE_URL}/chat/completions",
                headers=headers,
                json=payload,
                timeout=timeout,
            )
            response.raise_for_status()
            data = response.json()

            content = data["choices"][0]["message"]["content"]
            return {
                "model": model,
                "content": content,
                "usage": data.get("usage", {}),
            }

        except httpx.TimeoutException:
            print(f"Timeout querying {model}")
            return None
        except httpx.HTTPStatusError as e:
            print(f"HTTP error from {model}: {e.response.status_code}")
            return None
        except Exception as e:
            print(f"Error querying {model}: {e}")
            return None


async def query_models_parallel(
    models: list[str],
    messages: list[dict],
) -> dict[str, Optional[dict]]:
    """
    Query multiple models in parallel.

    Similar to llm-council's parallel query pattern for ensemble classification.

    Args:
        models: List of model IDs to query
        messages: Messages to send to each model

    Returns:
        Dict mapping model ID to response (or None if failed)
    """
    tasks = [query_model(model, messages) for model in models]
    results = await asyncio.gather(*tasks, return_exceptions=True)

    return {
        model: (result if not isinstance(result, Exception) else None)
        for model, result in zip(models, results)
    }


def parse_json_response(content: str) -> Optional[dict]:
    """
    Parse JSON from LLM response, handling common issues.

    Args:
        content: Raw response content from LLM

    Returns:
        Parsed JSON dict, or None if parsing fails
    """
    # Try direct parsing first
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        pass

    # Try to extract JSON from markdown code blocks
    if "```json" in content:
        start = content.find("```json") + 7
        end = content.find("```", start)
        if end > start:
            try:
                return json.loads(content[start:end].strip())
            except json.JSONDecodeError:
                pass

    # Try to find JSON object in response
    if "{" in content and "}" in content:
        start = content.find("{")
        end = content.rfind("}") + 1
        try:
            return json.loads(content[start:end])
        except json.JSONDecodeError:
            pass

    return None
