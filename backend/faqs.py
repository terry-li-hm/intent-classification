"""
FAQ data and direct FAQ matching for the bank chatbot.

FAQs serve two purposes:
1. Direct matching - return FAQ answer immediately for high-similarity matches
2. Augmented classification - provide FAQ context to improve intent classification
"""

# Bank FAQs organized by intent
# Each FAQ has a question (for embedding), answer, and linked intent
BANK_FAQS = [
    # Account Balance
    {
        "id": "faq_balance_1",
        "question": "How do I check my account balance?",
        "answer": "You can check your balance through our mobile app, online banking, at any ATM, or by asking me 'What's my balance?'",
        "intent": "account_balance",
    },
    {
        "id": "faq_balance_2",
        "question": "Why is my available balance different from my current balance?",
        "answer": "Your available balance reflects pending transactions and holds that haven't cleared yet. Your current balance shows all posted transactions.",
        "intent": "account_balance",
    },
    # Transfer Money
    {
        "id": "faq_transfer_1",
        "question": "How do I transfer money to another account?",
        "answer": "You can transfer money through online banking, our mobile app, or by visiting a branch. For transfers to others, you'll need their account number or email for Zelle.",
        "intent": "transfer_money",
    },
    {
        "id": "faq_transfer_2",
        "question": "What are the transfer limits?",
        "answer": "Daily transfer limits are $5,000 for internal transfers and $2,500 for external transfers. Wire transfers have a $25,000 daily limit. Contact us to request higher limits.",
        "intent": "transfer_money",
    },
    {
        "id": "faq_transfer_3",
        "question": "How long do transfers take?",
        "answer": "Internal transfers are instant. External transfers (ACH) take 1-3 business days. Wire transfers are same-day if submitted before 4 PM.",
        "intent": "transfer_money",
    },
    # Transaction History
    {
        "id": "faq_history_1",
        "question": "How can I see my transaction history?",
        "answer": "View your transaction history in online banking or our mobile app. You can also download statements going back 7 years.",
        "intent": "transaction_history",
    },
    {
        "id": "faq_history_2",
        "question": "How do I get a bank statement?",
        "answer": "Statements are available in online banking under 'Documents'. You can view, download, or print statements for any month. Paper statements can be mailed for a $3 fee.",
        "intent": "transaction_history",
    },
    # Card Services
    {
        "id": "faq_card_1",
        "question": "How do I report a lost or stolen card?",
        "answer": "Report immediately by calling our 24/7 line at 1-800-XXX-XXXX, through the mobile app, or online banking. We'll block your card and send a replacement within 5-7 business days.",
        "intent": "card_services",
    },
    {
        "id": "faq_card_2",
        "question": "How do I activate my new card?",
        "answer": "Activate your card by calling the number on the sticker, through online banking, or in our mobile app under Card Services > Activate Card.",
        "intent": "card_services",
    },
    {
        "id": "faq_card_3",
        "question": "How do I change my PIN?",
        "answer": "Change your PIN at any of our ATMs, through the mobile app, or by calling customer service. Never share your PIN with anyone.",
        "intent": "card_services",
    },
    {
        "id": "faq_card_4",
        "question": "How do I increase my credit limit?",
        "answer": "Request a credit limit increase through online banking or the mobile app. We'll review your account history and creditworthiness. Decisions are usually instant.",
        "intent": "card_services",
    },
    # Payment/Bill
    {
        "id": "faq_payment_1",
        "question": "How do I set up automatic payments?",
        "answer": "Set up autopay in online banking under Bill Pay > Manage Payments. You can schedule recurring payments for any biller on a weekly, monthly, or custom schedule.",
        "intent": "payment_bill",
    },
    {
        "id": "faq_payment_2",
        "question": "How do I pay my credit card bill?",
        "answer": "Pay your credit card through online banking, the mobile app, by mail, or set up autopay. Payments made before 5 PM are credited same day.",
        "intent": "payment_bill",
    },
    # Loan Inquiry
    {
        "id": "faq_loan_1",
        "question": "What are your current mortgage rates?",
        "answer": "Our current rates start at 6.5% APR for 30-year fixed and 5.9% APR for 15-year fixed. Rates vary based on credit score and down payment. Get a personalized quote online.",
        "intent": "loan_inquiry",
    },
    {
        "id": "faq_loan_2",
        "question": "How do I apply for a personal loan?",
        "answer": "Apply online in minutes at our website, visit a branch, or call us. You'll need ID, proof of income, and we'll check your credit. Decisions often same-day.",
        "intent": "loan_inquiry",
    },
    {
        "id": "faq_loan_3",
        "question": "How much can I borrow for a home?",
        "answer": "Use our mortgage calculator online to estimate. Generally, you can borrow up to 3-4x your annual income. Get pre-approved to know your exact amount.",
        "intent": "loan_inquiry",
    },
    # Account Management
    {
        "id": "faq_account_1",
        "question": "How do I open a new account?",
        "answer": "Open an account online in about 10 minutes, at any branch, or by calling us. You'll need a valid ID and Social Security number. Minimum opening deposit is $25.",
        "intent": "account_management",
    },
    {
        "id": "faq_account_2",
        "question": "How do I close my account?",
        "answer": "Close your account by visiting a branch or calling customer service. Ensure all pending transactions clear first. Remaining balance will be mailed as a check.",
        "intent": "account_management",
    },
    {
        "id": "faq_account_3",
        "question": "How do I update my address or phone number?",
        "answer": "Update your contact information in online banking under Settings > Profile, through the mobile app, or by calling customer service.",
        "intent": "account_management",
    },
    # Fraud Report
    {
        "id": "faq_fraud_1",
        "question": "What do I do if I see unauthorized transactions?",
        "answer": "Report immediately by calling 1-800-XXX-XXXX or through online banking. We'll freeze your account, investigate, and you're protected by our zero liability policy.",
        "intent": "fraud_report",
    },
    {
        "id": "faq_fraud_2",
        "question": "How do I dispute a charge?",
        "answer": "Dispute charges through online banking, the mobile app, or call us. Provide details about the transaction. Investigations typically take 10 business days.",
        "intent": "fraud_report",
    },
    # General Inquiry
    {
        "id": "faq_general_1",
        "question": "What are your branch hours?",
        "answer": "Most branches are open Mon-Fri 9 AM - 5 PM, Sat 9 AM - 1 PM. Use our branch locator online to find specific hours for your nearest location.",
        "intent": "general_inquiry",
    },
    {
        "id": "faq_general_2",
        "question": "Where is the nearest ATM?",
        "answer": "Find ATMs using our mobile app or website's ATM locator. We have over 30,000 fee-free ATMs nationwide through our network.",
        "intent": "general_inquiry",
    },
    {
        "id": "faq_general_3",
        "question": "How do I contact customer service?",
        "answer": "Call us 24/7 at 1-800-XXX-XXXX, chat through the mobile app, or visit any branch. For faster service, have your account number ready.",
        "intent": "general_inquiry",
    },
    # Support/Human
    {
        "id": "faq_support_1",
        "question": "Can I speak to a real person?",
        "answer": "Absolutely! Call 1-800-XXX-XXXX to speak with a representative 24/7, or visit any branch during business hours. I can also connect you now.",
        "intent": "support_human",
    },
]


def get_faqs_by_intent(intent: str) -> list[dict]:
    """Get all FAQs for a specific intent."""
    return [faq for faq in BANK_FAQS if faq["intent"] == intent]


def get_all_faq_questions() -> list[tuple[str, str]]:
    """Get all FAQ questions with their IDs for embedding."""
    return [(faq["id"], faq["question"]) for faq in BANK_FAQS]


def get_faq_by_id(faq_id: str) -> dict | None:
    """Get a specific FAQ by ID."""
    for faq in BANK_FAQS:
        if faq["id"] == faq_id:
            return faq
    return None
