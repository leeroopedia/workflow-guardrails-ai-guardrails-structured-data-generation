"""Structured output strategy selection.

This module provides different strategies for obtaining structured JSON
from LLMs, including function calling, JSON mode, and prompt engineering.
"""

from src.strategies.selector import StrategySelector, Strategy

__all__ = ["StrategySelector", "Strategy"]
