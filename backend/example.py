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
    # Uncomment below for batch demo (requires API key)
    # await demo_batch_classification()

    print("\n" + "=" * 60)
    print("Demo complete!")
    print("=" * 60)


if __name__ == "__main__":
    asyncio.run(main())
