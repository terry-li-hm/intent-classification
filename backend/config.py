"""
Configuration for the Bank Intent Classification Engine.

Inspired by llm-council's config pattern - defines intents, models, and classification settings.
"""
import os
from dotenv import load_dotenv

load_dotenv()

# OpenRouter API configuration
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

# Classification models - using multiple for ensemble confidence
# Similar to llm-council's council members pattern
CLASSIFIER_MODELS = [
    "anthropic/claude-sonnet-4",
    "openai/gpt-4o-mini",
    "google/gemini-2.0-flash-001",
]

# Primary model for single-model classification (faster, cheaper)
PRIMARY_MODEL = "anthropic/claude-sonnet-4"

# Bank-specific intents with descriptions and examples
BANK_INTENTS = {
    "account_balance": {
        "description": "User wants to check their account balance or available funds",
        "examples": [
            "What's my balance?",
            "How much money do I have?",
            "Show me my account balance",
            "What's available in my checking account?",
        ],
        "slots": ["account_type"],  # Optional slot extraction
    },
    "transfer_money": {
        "description": "User wants to transfer money between accounts or to another person",
        "examples": [
            "Transfer $500 to my savings",
            "Send money to John",
            "Move funds to my other account",
            "I need to wire money",
        ],
        "slots": ["amount", "from_account", "to_account", "recipient"],
    },
    "transaction_history": {
        "description": "User wants to view past transactions or statements",
        "examples": [
            "Show my recent transactions",
            "What did I spend last month?",
            "Can I see my statement?",
            "List my purchases",
        ],
        "slots": ["account_type", "date_range"],
    },
    "card_services": {
        "description": "User needs help with debit/credit cards - activation, blocking, limits",
        "examples": [
            "I lost my card",
            "Block my debit card",
            "Activate my new card",
            "Increase my credit limit",
            "My card was stolen",
        ],
        "slots": ["card_type", "action"],
    },
    "payment_bill": {
        "description": "User wants to pay a bill or set up recurring payments",
        "examples": [
            "Pay my electricity bill",
            "Set up autopay",
            "Schedule a payment",
            "Pay my credit card bill",
        ],
        "slots": ["biller", "amount", "date"],
    },
    "loan_inquiry": {
        "description": "User asking about loans, mortgages, or credit products",
        "examples": [
            "What are your mortgage rates?",
            "I want to apply for a loan",
            "Check my loan status",
            "How much can I borrow?",
        ],
        "slots": ["loan_type", "amount"],
    },
    "account_management": {
        "description": "User wants to open, close, or modify account settings",
        "examples": [
            "Open a new savings account",
            "Close my account",
            "Update my address",
            "Change my phone number",
        ],
        "slots": ["account_type", "action"],
    },
    "fraud_report": {
        "description": "User reporting suspicious activity or unauthorized transactions",
        "examples": [
            "I see a charge I didn't make",
            "Someone hacked my account",
            "Report fraud",
            "Unauthorized transaction",
            "I think my account was compromised",
        ],
        "slots": ["transaction_id", "amount"],
        "priority": "high",  # Flag for escalation
    },
    "support_human": {
        "description": "User explicitly wants to speak to a human agent",
        "examples": [
            "Talk to a human",
            "Speak to an agent",
            "Get me a representative",
            "I need customer service",
        ],
        "slots": [],
        "priority": "escalate",
    },
    "general_inquiry": {
        "description": "General questions about bank services, hours, locations",
        "examples": [
            "What are your hours?",
            "Where's the nearest branch?",
            "What services do you offer?",
            "Tell me about your bank",
        ],
        "slots": [],
    },
    "out_of_scope": {
        "description": "Request is not related to banking services",
        "examples": [
            "What's the weather?",
            "Tell me a joke",
            "Who won the game?",
        ],
        "slots": [],
    },
}

# Classification settings
CLASSIFICATION_CONFIG = {
    # Minimum confidence threshold for accepting a classification
    "confidence_threshold": 0.7,
    # Use ensemble (multiple models) for higher confidence
    "use_ensemble": False,  # Set True for production
    # Number of top intents to return
    "top_k": 3,
    # Enable slot extraction
    "extract_slots": True,
    # Timeout for API calls (seconds)
    "timeout": 30,
}

# Prompt templates
CLASSIFICATION_PROMPT = """You are an intent classifier for a bank's customer service chatbot.

Given a customer message, classify it into one of the following intents:

{intents_description}

Respond with a JSON object containing:
- "intent": the most likely intent key
- "confidence": a float between 0 and 1 indicating confidence
- "reasoning": brief explanation of why this intent was chosen
- "alternatives": list of other possible intents with their confidence scores

Customer message: "{message}"

Respond ONLY with valid JSON, no other text."""

SLOT_EXTRACTION_PROMPT = """Extract relevant information from this banking customer message.

Intent: {intent}
Message: "{message}"

Extract these slots if present: {slots}

Respond with a JSON object mapping slot names to extracted values.
Use null for slots not mentioned. Respond ONLY with valid JSON."""
