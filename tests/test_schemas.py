"""Tests for Pydantic schema definitions.

Verifies that schema models can be instantiated, serialized, and
produce correct JSON Schema output for Guard consumption.
"""

import json
from typing import List

from pydantic import ValidationError
import pytest

from src.schemas.models import (
    Address,
    ActionItem,
    CustomerProfile,
    MeetingNotes,
    ProductReview,
    Sentiment,
)


class TestCustomerProfile:
    def test_minimal_creation(self):
        profile = CustomerProfile(name="Jane Doe")
        assert profile.name == "Jane Doe"
        assert profile.email is None
        assert profile.age is None
        assert profile.address is None
        assert profile.interests == []

    def test_full_creation(self):
        profile = CustomerProfile(
            name="John Smith",
            email="john@example.com",
            age=30,
            address=Address(
                street="123 Main St",
                city="Springfield",
                state="IL",
                zip_code="62701",
            ),
            interests=["hiking", "reading"],
        )
        assert profile.name == "John Smith"
        assert profile.email == "john@example.com"
        assert profile.address.city == "Springfield"
        assert len(profile.interests) == 2

    def test_json_schema_generation(self):
        schema = CustomerProfile.model_json_schema()
        assert "properties" in schema
        assert "name" in schema["properties"]
        assert "email" in schema["properties"]

    def test_serialization_roundtrip(self):
        profile = CustomerProfile(name="Test", interests=["a", "b"])
        data = profile.model_dump()
        restored = CustomerProfile(**data)
        assert restored.name == profile.name
        assert restored.interests == profile.interests


class TestProductReview:
    def test_valid_rating(self):
        review = ProductReview(
            product_name="Widget",
            rating=4,
            sentiment=Sentiment.POSITIVE,
            summary="Good product.",
        )
        assert review.rating == 4

    def test_invalid_rating_too_high(self):
        with pytest.raises(ValidationError):
            ProductReview(
                product_name="Widget",
                rating=6,
                sentiment=Sentiment.POSITIVE,
                summary="Good product.",
            )

    def test_invalid_rating_too_low(self):
        with pytest.raises(ValidationError):
            ProductReview(
                product_name="Widget",
                rating=0,
                sentiment=Sentiment.NEGATIVE,
                summary="Bad product.",
            )

    def test_enum_field(self):
        review = ProductReview(
            product_name="Gadget",
            rating=3,
            sentiment=Sentiment.MIXED,
            summary="Mixed feelings.",
        )
        assert review.sentiment == Sentiment.MIXED
        assert review.sentiment.value == "mixed"


class TestMeetingNotes:
    def test_nested_action_items(self):
        notes = MeetingNotes(
            title="Sprint Review",
            date="2025-01-15",
            attendees=["Alice", "Bob"],
            action_items=[
                ActionItem(
                    description="Update docs",
                    assignee="Alice",
                    due_date="2025-01-20",
                ),
                ActionItem(description="Review PR"),
            ],
            summary="Reviewed sprint progress.",
        )
        assert len(notes.action_items) == 2
        assert notes.action_items[0].assignee == "Alice"
        assert notes.action_items[1].assignee is None

    def test_json_roundtrip(self):
        notes = MeetingNotes(
            title="Standup",
            date="2025-01-15",
            attendees=["Dev1"],
            summary="Quick sync.",
        )
        json_str = notes.model_dump_json()
        restored = MeetingNotes.model_validate_json(json_str)
        assert restored.title == notes.title
