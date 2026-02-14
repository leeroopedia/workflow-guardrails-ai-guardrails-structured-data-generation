"""Guard factory for creating configured Guard instances.

Provides a convenience function that creates a Guard from a Pydantic
model with sensible defaults and optional validator chaining.

Usage:
    from src.guard.factory import create_guard
    from src.schemas.models import CustomerProfile

    guard = create_guard(CustomerProfile)
"""

import logging
from typing import Any, Dict, List, Optional, Type, Union

from guardrails import Guard
from pydantic import BaseModel

logger = logging.getLogger(__name__)


def create_guard(
    output_class: Union[Type[BaseModel], List[Type[BaseModel]]],
    *,
    name: Optional[str] = None,
    description: Optional[str] = None,
    messages: Optional[List[Dict[str, Any]]] = None,
    reask_messages: Optional[List[Dict[str, Any]]] = None,
    output_formatter: Optional[str] = None,
) -> Guard:
    """Create a Guard configured for structured output generation.

    Wraps ``Guard.for_pydantic`` with logging and sensible defaults.

    Args:
        output_class: Pydantic BaseModel class (or List[BaseModel])
            defining the desired output schema.
        name: Optional unique name for this guard instance.
        description: Optional human-readable description.
        messages: Default LLM messages (prompt template).
        reask_messages: Messages used when re-asking after validation failure.
        output_formatter: Output formatter name. Use ``"jsonformer"`` for
            constrained decoding with HuggingFace models, or ``None``
            for the default passthrough.

    Returns:
        A configured Guard instance ready for structured generation.

    Example:
        >>> guard = create_guard(
        ...     CustomerProfile,
        ...     name="customer-extractor",
        ...     description="Extracts customer profiles from text",
        ... )
    """
    model_name = (
        output_class.__name__
        if isinstance(output_class, type)
        else str(output_class)
    )
    logger.info("Creating guard for Pydantic model: %s", model_name)

    guard = Guard.for_pydantic(
        output_class=output_class,
        name=name,
        description=description,
        messages=messages,
        reask_messages=reask_messages,
        output_formatter=output_formatter,
    )

    logger.info(
        "Guard created: name=%s, output_type=%s",
        guard.name,
        guard._output_type if hasattr(guard, "_output_type") else "unknown",
    )
    return guard
