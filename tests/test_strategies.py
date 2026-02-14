"""Tests for strategy selection.

Verifies that each strategy produces the correct kwargs structure
for Guard invocation.
"""

from unittest.mock import MagicMock, patch

import pytest

from src.strategies.selector import Strategy, StrategySelector


class TestStrategy:
    def test_enum_values(self):
        assert Strategy.FUNCTION_CALLING.value == "function_calling"
        assert Strategy.JSON_MODE.value == "json_mode"
        assert Strategy.PROMPT_SUFFIX.value == "prompt_suffix"

    def test_from_string(self):
        assert Strategy("function_calling") == Strategy.FUNCTION_CALLING
        assert Strategy("json_mode") == Strategy.JSON_MODE


class TestStrategySelector:
    @pytest.fixture
    def mock_guard(self):
        guard = MagicMock()
        guard.json_function_calling_tool.return_value = [
            {"type": "function", "function": {"name": "gd_response_tool"}}
        ]
        guard.response_format_json_schema = {
            "type": "json_schema",
            "json_schema": {"name": "Test", "strict": True},
        }
        return guard

    def test_function_calling_kwargs(self, mock_guard):
        selector = StrategySelector(mock_guard)
        kwargs = selector.build_kwargs(Strategy.FUNCTION_CALLING)
        assert "tools" in kwargs
        assert "tool_choice" in kwargs
        assert kwargs["tool_choice"] == "required"

    def test_json_mode_kwargs(self, mock_guard):
        selector = StrategySelector(mock_guard)
        kwargs = selector.build_kwargs(Strategy.JSON_MODE)
        assert "response_format" in kwargs

    def test_prompt_suffix_kwargs(self, mock_guard):
        selector = StrategySelector(mock_guard)
        kwargs = selector.build_kwargs(Strategy.PROMPT_SUFFIX)
        assert kwargs == {}

    def test_unknown_strategy_raises(self, mock_guard):
        selector = StrategySelector(mock_guard)
        with pytest.raises(ValueError, match="Unknown strategy"):
            selector.build_kwargs("nonexistent")
