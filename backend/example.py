"""
Example usage of the Bank Intent Classification Engine.

Run with: python -m backend.example
"""
import asyncio
from .classifier import classify, classify_batch


async def demo_single_classification():
    """Demonstrate single message classification."""
    print("=" * 60)
    print("SINGLE MESSAGE CLASSIFICATION DEMO")
    print("=" * 60)

    test_messages = [
        "What's my account balance?",
        "I want to transfer $500 to my savings account",
        "Someone made a charge I didn't authorize!",
        "Can I speak to a real person please?",
        "What are your mortgage rates right now?",
        "What's the weather like today?",
    ]

    for message in test_messages:
        print(f"\nMessage: \"{message}\"")
        result = await classify(message)
        print(f"  Intent: {result.intent}")
        print(f"  Confidence: {result.confidence:.2f}")
        print(f"  Reasoning: {result.reasoning}")
        if result.slots:
            print(f"  Slots: {result.slots}")
        if result.priority:
            print(f"  Priority: {result.priority}")
        if result.alternatives:
            print(f"  Alternatives: {[a['intent'] for a in result.alternatives[:2]]}")


async def demo_ensemble_classification():
    """Demonstrate ensemble classification with multiple models."""
    print("\n" + "=" * 60)
    print("ENSEMBLE CLASSIFICATION DEMO")
    print("=" * 60)

    # Test with ambiguous message
    message = "I need help with my card"
    print(f"\nMessage: \"{message}\"")

    result = await classify(message, use_ensemble=True)
    print(f"  Intent: {result.intent}")
    print(f"  Confidence: {result.confidence:.2f}")

    if result.ensemble_votes:
        print("  Model votes:")
        for intent, votes in result.ensemble_votes.items():
            models = [v["model"].split("/")[-1] for v in votes]
            print(f"    {intent}: {models}")


async def demo_batch_classification():
    """Demonstrate batch classification."""
    print("\n" + "=" * 60)
    print("BATCH CLASSIFICATION DEMO")
    print("=" * 60)

    messages = [
        "Check my balance",
        "Transfer money",
        "Block my card",
        "What are your hours?",
    ]

    print(f"\nClassifying {len(messages)} messages in parallel...")
    results = await classify_batch(messages)

    for msg, result in zip(messages, results):
        print(f"  \"{msg}\" -> {result.intent} ({result.confidence:.2f})")


async def main():
    """Run all demos."""
    print("\n🏦 Bank Intent Classification Engine Demo\n")

    await demo_single_classification()
    # Uncomment below for ensemble demo (requires API key and multiple model calls)
    # await demo_ensemble_classification()
    # await demo_batch_classification()

    print("\n" + "=" * 60)
    print("Demo complete!")
    print("=" * 60)


if __name__ == "__main__":
    asyncio.run(main())
