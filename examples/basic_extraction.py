#!/usr/bin/env python3
"""Basic example: Extract a customer profile from unstructured text.

This minimal example demonstrates the core structured data generation
workflow in just a few lines of code.

Prerequisites:
    pip install guardrails-ai pydantic openai
    export OPENAI_API_KEY="your-key-here"

Usage:
    python examples/basic_extraction.py
"""

import json

from guardrails import Guard
from pydantic import BaseModel, Field
from typing import List, Optional


# Step 1: Define the output schema as a Pydantic model
class CustomerProfile(BaseModel):
    """Customer profile extracted from text."""

    name: str = Field(description="Full name of the customer.")
    email: Optional[str] = Field(
        default=None, description="Email address, or null if not mentioned."
    )
    age: Optional[int] = Field(
        default=None, description="Age in years, or null if not mentioned."
    )
    interests: List[str] = Field(
        default_factory=list, description="List of hobbies or interests."
    )


# Step 2: Create a Guard from the Pydantic model
guard = Guard.for_pydantic(output_class=CustomerProfile)

# Step 3: Prepare the input
input_text = (
    "My name is Sarah Chen and I'm 28 years old. I love hiking, "
    "photography, and cooking Italian food. You can reach me at "
    "sarah.chen@example.com."
)

# Step 4: Execute the Guard with function calling strategy
result = guard(
    model="gpt-4o-mini",
    messages=[
        {
            "role": "user",
            "content": (
                f"Extract a customer profile from this text:\n\n{input_text}"
            ),
        }
    ],
    tools=guard.json_function_calling_tool(),
    tool_choice="required",
    temperature=0.0,
)

# Step 5: Consume the validated output
if result.validation_passed:
    print("Validation passed!")
    print(json.dumps(result.validated_output, indent=2))

    # Optionally convert back to Pydantic model
    profile = CustomerProfile(**result.validated_output)
    print(f"\nName: {profile.name}")
    print(f"Email: {profile.email}")
    print(f"Age: {profile.age}")
    print(f"Interests: {', '.join(profile.interests)}")
else:
    print("Validation failed!")
    print(f"Error: {result.error}")
