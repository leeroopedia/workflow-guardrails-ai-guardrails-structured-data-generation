"""Strategy selection for structured LLM output.

Provides a unified interface for choosing how the LLM should produce
structured JSON. Each strategy has different trade-offs in terms of
reliability, model compatibility, and flexibility.

Strategies:
    - function_calling: Uses OpenAI-compatible tool/function calling.
      Most reliable for supported models (GPT-4, GPT-3.5-turbo, etc.).

    - json_mode: Uses the response_format parameter with strict JSON
      schema enforcement. Requires model support for structured outputs.

    - prompt_suffix: Appends a JSON schema description to the prompt.
      Works with any model but relies on the LLM following instructions.

Usage:
    from src.strategies.selector import StrategySelector, Strategy

    selector = StrategySelector(guard)
    kwargs = selector.build_kwargs(Strategy.FUNCTION_CALLING)
    result = guard(model="gpt-4o-mini", messages=messages, **kwargs)
"""

import logging
from enum import Enum
from typing import Any, Dict, Optional

from guardrails import Guard

logger = logging.getLogger(__name__)


class Strategy(str, Enum):
    """Available structured output strategies."""

    FUNCTION_CALLING = "function_calling"
    JSON_MODE = "json_mode"
    PROMPT_SUFFIX = "prompt_suffix"


class StrategySelector:
    """Builds LLM call kwargs based on the selected output strategy.

    Args:
        guard: A Guard instance configured with a Pydantic output schema.
    """

    def __init__(self, guard: Guard) -> None:
        self._guard = guard

    def build_kwargs(
        self,
        strategy: Strategy,
        existing_tools: Optional[list] = None,
    ) -> Dict[str, Any]:
        """Build keyword arguments for the Guard call based on strategy.

        Args:
            strategy: The structured output strategy to use.
            existing_tools: For function_calling strategy, any existing
                tools to merge with the Guardrails response tool.

        Returns:
            Dictionary of kwargs to pass to guard().

        Raises:
            ValueError: If the strategy is not recognized.
        """
        if strategy == Strategy.FUNCTION_CALLING:
            return self._build_function_calling_kwargs(existing_tools)
        elif strategy == Strategy.JSON_MODE:
            return self._build_json_mode_kwargs()
        elif strategy == Strategy.PROMPT_SUFFIX:
            return self._build_prompt_suffix_kwargs()
        else:
            raise ValueError(f"Unknown strategy: {strategy}")

    def _build_function_calling_kwargs(
        self, existing_tools: Optional[list] = None
    ) -> Dict[str, Any]:
        """Build kwargs for OpenAI function/tool calling strategy.

        Creates an OpenAI-compatible tools list with a ``gd_response_tool``
        that encodes the output JSON schema. The LLM is instructed to call
        this tool, producing structured output.
        """
        logger.info("Using function calling strategy")
        tools = self._guard.json_function_calling_tool(tools=existing_tools)
        return {
            "tools": tools,
            "tool_choice": "required",
        }

    def _build_json_mode_kwargs(self) -> Dict[str, Any]:
        """Build kwargs for JSON mode / strict JSON schema strategy.

        Uses the response_format parameter with the guard's JSON schema,
        enabling strict schema enforcement at the model level.
        """
        logger.info("Using JSON mode strategy")
        response_format = self._guard.response_format_json_schema
        return {
            "response_format": response_format,
        }

    def _build_prompt_suffix_kwargs(self) -> Dict[str, Any]:
        """Build kwargs for prompt suffix strategy.

        Returns empty kwargs since the schema information is injected
        into the prompt by Guardrails automatically when no tools or
        response_format are provided.
        """
        logger.info("Using prompt suffix strategy (schema appended to prompt)")
        return {}
