#!/usr/bin/env python3
"""Example: Extract complex nested data (meeting notes with action items).

Demonstrates using nested Pydantic models with lists of objects for
more complex structured extraction tasks.

Prerequisites:
    pip install guardrails-ai pydantic openai
    export OPENAI_API_KEY="your-key-here"

Usage:
    python examples/nested_schema_example.py
"""

import json

from guardrails import Guard
from pydantic import BaseModel, Field
from typing import List, Optional


class ActionItem(BaseModel):
    """A single action item from a meeting."""

    description: str = Field(description="What needs to be done.")
    assignee: Optional[str] = Field(
        default=None, description="Person responsible."
    )
    due_date: Optional[str] = Field(
        default=None, description="Due date (YYYY-MM-DD)."
    )


class MeetingNotes(BaseModel):
    """Structured meeting notes."""

    title: str = Field(description="Meeting title.")
    date: str = Field(description="Meeting date (YYYY-MM-DD).")
    attendees: List[str] = Field(description="People who attended.")
    key_decisions: List[str] = Field(
        default_factory=list, description="Decisions made."
    )
    action_items: List[ActionItem] = Field(
        default_factory=list, description="Follow-up tasks."
    )
    summary: str = Field(description="Brief summary.")


guard = Guard.for_pydantic(output_class=MeetingNotes)

transcript = (
    "Q3 Planning Meeting - January 15, 2025. Present: Alice, Bob, Carol, "
    "Dave. We discussed the roadmap for Q3. Alice proposed moving the "
    "launch date to March 1st, which everyone agreed to. Bob will prepare "
    "the marketing materials by February 10th. Carol is responsible for "
    "the technical review, due February 5th. Dave raised concerns about "
    "staffing and will draft a hiring plan by January 25th. We also "
    "decided to switch from weekly to biweekly syncs starting next month."
)

result = guard(
    model="gpt-4o-mini",
    messages=[
        {
            "role": "user",
            "content": (
                "Extract structured meeting notes from this transcript:"
                f"\n\n{transcript}"
            ),
        }
    ],
    tools=guard.json_function_calling_tool(),
    tool_choice="required",
    temperature=0.0,
)

if result.validation_passed:
    notes = result.validated_output
    print("Meeting Notes:")
    print(f"  Title: {notes['title']}")
    print(f"  Date: {notes['date']}")
    print(f"  Attendees: {', '.join(notes['attendees'])}")
    print(f"  Summary: {notes['summary']}")
    print(f"\n  Key Decisions ({len(notes['key_decisions'])}):")
    for decision in notes["key_decisions"]:
        print(f"    - {decision}")
    print(f"\n  Action Items ({len(notes['action_items'])}):")
    for item in notes["action_items"]:
        assignee = item.get("assignee", "Unassigned")
        due = item.get("due_date", "No date")
        print(f"    - {item['description']} [{assignee}, due: {due}]")

    print("\n\nFull JSON output:")
    print(json.dumps(notes, indent=2))
else:
    print(f"Failed: {result.error}")
