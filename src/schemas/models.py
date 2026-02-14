"""Pydantic model definitions for structured LLM output.

Each model defines the expected shape and types of data the LLM should
produce. Field descriptions guide the LLM's generation, and optional
Guardrails validators enforce per-field constraints.

Usage:
    from src.schemas.models import CustomerProfile

    # Use with Guard.for_pydantic to create a validated generation pipeline
    guard = Guard.for_pydantic(output_class=CustomerProfile)
"""

from enum import Enum
from typing import List, Optional

from pydantic import BaseModel, Field


class Address(BaseModel):
    """A physical mailing address."""

    street: str = Field(
        description="Street address including number and street name."
    )
    city: str = Field(description="City name.")
    state: str = Field(description="State or province abbreviation.")
    zip_code: str = Field(description="Postal or ZIP code.")
    country: str = Field(
        default="US",
        description="ISO 3166-1 alpha-2 country code.",
    )


class CustomerProfile(BaseModel):
    """Structured customer profile extracted from unstructured text.

    This model demonstrates nested objects, optional fields, and
    list types for structured extraction use cases.
    """

    name: str = Field(description="Full name of the customer.")
    email: Optional[str] = Field(
        default=None,
        description="Email address, or null if not mentioned.",
    )
    age: Optional[int] = Field(
        default=None,
        description="Age in years, or null if not mentioned.",
    )
    address: Optional[Address] = Field(
        default=None,
        description="Mailing address, or null if not provided.",
    )
    interests: List[str] = Field(
        default_factory=list,
        description="List of hobbies or interests mentioned.",
    )


class Sentiment(str, Enum):
    """Sentiment classification."""

    POSITIVE = "positive"
    NEGATIVE = "negative"
    NEUTRAL = "neutral"
    MIXED = "mixed"


class ProductReview(BaseModel):
    """Structured product review extracted from free-form text.

    Demonstrates enum fields and numeric scoring for
    classification and extraction tasks.
    """

    product_name: str = Field(description="Name of the reviewed product.")
    rating: int = Field(
        description="Rating from 1 to 5 stars.",
        ge=1,
        le=5,
    )
    sentiment: Sentiment = Field(
        description="Overall sentiment of the review."
    )
    pros: List[str] = Field(
        default_factory=list,
        description="List of positive aspects mentioned.",
    )
    cons: List[str] = Field(
        default_factory=list,
        description="List of negative aspects mentioned.",
    )
    summary: str = Field(
        description="One-sentence summary of the review."
    )


class ActionItem(BaseModel):
    """A single action item from meeting notes."""

    description: str = Field(description="What needs to be done.")
    assignee: Optional[str] = Field(
        default=None,
        description="Person responsible, or null if unassigned.",
    )
    due_date: Optional[str] = Field(
        default=None,
        description="Due date in YYYY-MM-DD format, or null if not set.",
    )


class MeetingNotes(BaseModel):
    """Structured meeting notes extracted from a transcript or summary.

    Demonstrates nested list-of-objects for more complex extraction tasks.
    """

    title: str = Field(description="Meeting title or topic.")
    date: str = Field(description="Meeting date in YYYY-MM-DD format.")
    attendees: List[str] = Field(
        description="List of people who attended the meeting."
    )
    key_decisions: List[str] = Field(
        default_factory=list,
        description="Important decisions made during the meeting.",
    )
    action_items: List[ActionItem] = Field(
        default_factory=list,
        description="Follow-up tasks assigned during the meeting.",
    )
    summary: str = Field(
        description="Brief summary of what was discussed."
    )
