"""
Unit tests for the intent classifier.

Tests parsing logic and classification flow without making API calls.
"""
import pytest
from backend.llm_client import parse_json_response
from backend.classifier import build_intents_description, IntentResult
from backend.config import BANK_INTENTS


class TestJsonParsing:
    """Test JSON response parsing from LLM outputs."""

    def test_parse_clean_json(self):
        content = '{"intent": "account_balance", "confidence": 0.95}'
        result = parse_json_response(content)
        assert result is not None
        assert result["intent"] == "account_balance"
        assert result["confidence"] == 0.95

    def test_parse_json_with_markdown(self):
        content = '''Here's my analysis:
```json
{"intent": "transfer_money", "confidence": 0.87}
```
'''
        result = parse_json_response(content)
        assert result is not None
        assert result["intent"] == "transfer_money"

    def test_parse_json_with_surrounding_text(self):
        content = '''Based on the message, I classify this as:
{"intent": "fraud_report", "confidence": 0.99, "reasoning": "urgent"}
This seems like a fraud case.'''
        result = parse_json_response(content)
        assert result is not None
        assert result["intent"] == "fraud_report"

    def test_parse_invalid_json(self):
        content = "This is not JSON at all"
        result = parse_json_response(content)
        assert result is None


class TestIntentConfig:
    """Test intent configuration."""

    def test_all_intents_have_required_fields(self):
        for intent_key, intent_data in BANK_INTENTS.items():
            assert "description" in intent_data, f"{intent_key} missing description"
            assert "examples" in intent_data, f"{intent_key} missing examples"
            assert len(intent_data["examples"]) > 0, f"{intent_key} has no examples"

    def test_critical_intents_exist(self):
        critical_intents = [
            "account_balance",
            "transfer_money",
            "fraud_report",
            "support_human",
        ]
        for intent in critical_intents:
            assert intent in BANK_INTENTS, f"Critical intent {intent} missing"

    def test_fraud_report_has_high_priority(self):
        assert BANK_INTENTS["fraud_report"].get("priority") == "high"

    def test_support_human_has_escalate_priority(self):
        assert BANK_INTENTS["support_human"].get("priority") == "escalate"


class TestIntentsDescription:
    """Test prompt building."""

    def test_build_intents_description_includes_all_intents(self):
        description = build_intents_description()
        for intent_key in BANK_INTENTS:
            assert intent_key in description


class TestIntentResult:
    """Test IntentResult dataclass."""

    def test_to_dict_includes_all_fields(self):
        result = IntentResult(
            intent="account_balance",
            confidence=0.95,
            reasoning="User asked about balance",
            alternatives=[{"intent": "transaction_history", "confidence": 0.3}],
            slots={"account_type": "checking"},
            priority="normal",
        )
        d = result.to_dict()
        assert d["intent"] == "account_balance"
        assert d["confidence"] == 0.95
        assert d["reasoning"] == "User asked about balance"
        assert len(d["alternatives"]) == 1
        assert d["slots"]["account_type"] == "checking"

    def test_default_values(self):
        result = IntentResult(
            intent="test",
            confidence=0.5,
            reasoning="test",
        )
        d = result.to_dict()
        assert d["alternatives"] == []
        assert d["slots"] == {}
        assert d["ensemble_votes"] is None
