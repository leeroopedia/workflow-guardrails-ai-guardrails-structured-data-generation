#!/usr/bin/env python3
"""Example: Structured output using JSON mode (strict schema enforcement).

Demonstrates using the response_format parameter for models that support
strict JSON schema enforcement, such as GPT-4o and GPT-4o-mini.

Prerequisites:
    pip install guardrails-ai pydantic openai
    export OPENAI_API_KEY="your-key-here"

Usage:
    python examples/json_mode_example.py
"""

import json

from guardrails import Guard
from pydantic import BaseModel, Field
from typing import List


class ProductReview(BaseModel):
    """Structured product review."""

    product_name: str = Field(description="Name of the product.")
    rating: int = Field(description="Rating from 1-5.", ge=1, le=5)
    pros: List[str] = Field(description="Positive aspects.")
    cons: List[str] = Field(description="Negative aspects.")
    summary: str = Field(description="One-sentence summary.")


# Create guard and get response_format
guard = Guard.for_pydantic(output_class=ProductReview)

review_text = (
    "I bought the UltraBook Pro last month. The screen is gorgeous and "
    "the battery lasts all day - easily 12 hours. The keyboard is a bit "
    "mushy though, and at $1500 it's overpriced compared to competitors. "
    "Overall I'd give it 4 out of 5 stars. A solid laptop for most users."
)

# Use JSON mode strategy with response_format
result = guard(
    model="gpt-4o-mini",
    messages=[
        {
            "role": "user",
            "content": (
                f"Extract a product review from this text:\n\n{review_text}"
            ),
        }
    ],
    response_format=guard.response_format_json_schema,
    temperature=0.0,
)

if result.validation_passed:
    print("Product Review (JSON Mode):")
    print(json.dumps(result.validated_output, indent=2))
else:
    print(f"Failed: {result.error}")
