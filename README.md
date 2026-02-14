# Guardrails Structured Data Generation

> Generate validated, structured JSON from LLMs using Pydantic schemas and multiple output strategies.

## Overview

### What is this?

This workflow turns free-form LLM text responses into clean, typed, validated JSON data. You define the shape of the data you want using a Pydantic model, and Guardrails ensures the LLM output conforms to that shape -- automatically handling parsing, type coercion, validation, and retry logic.

### Why use this?

LLMs produce unstructured text by default. If your application needs to consume LLM output programmatically (store it in a database, pass it to an API, render it in a UI), you need that output in a predictable structure. Without this workflow, you'd need to write custom JSON parsing, handle malformed responses, implement retry logic, and validate field types manually. Guardrails handles all of this in a single `guard()` call.

### When to use this?

Use this workflow when:
- You need an LLM to return data in a specific JSON schema
- Downstream code expects typed, validated data (not raw text)
- You want automatic retries when the LLM produces invalid output

**Example use cases:**
- Extracting entities (people, companies, addresses) from unstructured text
- Generating form data or structured reports from natural language
- Building data pipelines where LLM output feeds into typed APIs
- Converting meeting transcripts into structured notes with action items

---

## Quick Start

### Prerequisites

- Python 3.10+
- An OpenAI API key (or any LiteLLM-compatible provider)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-guardrails-ai-guardrails-structured-data-generation.git
cd workflow-guardrails-ai-guardrails-structured-data-generation
pip install -r requirements.txt
```

### Set your API key

```bash
export OPENAI_API_KEY="your-key-here"
```

### Basic Usage

```bash
# Extract a customer profile from text
python scripts/generate.py \
    --input "Sarah Chen, 28, software engineer in San Francisco. Loves hiking and photography. Email: sarah@example.com"

# Extract a product review
python scripts/generate.py \
    --input "Great laptop, 4 stars. Fast processor but battery could be better." \
    --schema product_review

# Use JSON mode strategy instead of function calling
python scripts/generate.py \
    --input "Sprint review meeting, Jan 15. Alice and Bob attended." \
    --schema meeting_notes \
    --strategy json_mode
```

### Minimal Python Example

```python
from guardrails import Guard
from pydantic import BaseModel, Field
from typing import List, Optional

class CustomerProfile(BaseModel):
    name: str = Field(description="Full name of the customer.")
    email: Optional[str] = Field(default=None, description="Email address.")
    interests: List[str] = Field(default_factory=list, description="Hobbies.")

guard = Guard.for_pydantic(output_class=CustomerProfile)

result = guard(
    model="gpt-4o-mini",
    messages=[{"role": "user", "content": "Extract a profile: Sarah Chen, likes hiking."}],
    tools=guard.json_function_calling_tool(),
    tool_choice="required",
)

print(result.validated_output)
# {"name": "Sarah Chen", "email": null, "interests": ["hiking"]}
```

---

## Project Structure

```
workflow-guardrails-ai-guardrails-structured-data-generation/
├── README.md
├── requirements.txt
├── config/
│   └── default.yaml              # Default LLM and strategy settings
├── src/
│   ├── __init__.py
│   ├── schemas/                   # Pydantic model definitions
│   │   ├── __init__.py
│   │   └── models.py              # CustomerProfile, ProductReview, MeetingNotes
│   ├── strategies/                # Structured output strategy selection
│   │   ├── __init__.py
│   │   └── selector.py            # StrategySelector (function calling, JSON mode, prompt suffix)
│   ├── guard/                     # Guard creation and configuration
│   │   ├── __init__.py
│   │   └── factory.py             # create_guard() convenience function
│   └── output/                    # Output consumption utilities
│       ├── __init__.py
│       └── consumer.py            # consume_outcome(), outcome_to_model()
├── scripts/
│   ├── generate.py                # Main entry point for structured generation
│   └── compare_strategies.py      # Run all strategies side-by-side
├── examples/
│   ├── basic_extraction.py        # Minimal customer profile extraction
│   ├── json_mode_example.py       # Using JSON mode strategy
│   └── nested_schema_example.py   # Nested models (meeting notes)
├── tests/
│   ├── test_schemas.py            # Schema instantiation and validation tests
│   └── test_strategies.py         # Strategy selection unit tests
└── .gitignore
```

**Why this structure?** The workflow has four distinct concerns that map naturally to directories: defining output schemas (`schemas/`), choosing how to get structured output from the LLM (`strategies/`), creating and configuring Guards (`guard/`), and consuming results (`output/`). Scripts provide CLI entry points, and examples show self-contained usage patterns.

---

## Configuration

Settings are loaded from `config/default.yaml` and can be overridden with CLI flags.

### Key Parameters

| Parameter | Description | Default | CLI Flag |
|-----------|-------------|---------|----------|
| `llm.model` | LLM model identifier | `gpt-4o-mini` | `--model` |
| `llm.temperature` | Sampling temperature | `0.0` | `--temperature` |
| `strategy` | Output strategy | `function_calling` | `--strategy` |
| `guard.num_reasks` | Max retry attempts | `1` | `--num-reasks` |

### Output Strategies

| Strategy | How it works | Best for |
|----------|-------------|----------|
| `function_calling` | Uses OpenAI tool/function calling | Most reliable; GPT-3.5+, GPT-4 |
| `json_mode` | Uses `response_format` with strict schema | Models supporting structured outputs |
| `prompt_suffix` | Appends schema to the prompt | Any model (least reliable) |

---

## Detailed Usage

### Step-by-Step Guide

The workflow follows five steps:

1. **Define a Pydantic model** -- Declare the output shape with typed fields and descriptions. Field descriptions are included in the LLM prompt and directly influence output quality.

2. **Create a Guard** -- Call `Guard.for_pydantic(output_class=YourModel)` to create a Guard that knows about your schema. Validators from fields are automatically extracted.

3. **Select a strategy** -- Choose function calling, JSON mode, or prompt suffix based on your model's capabilities.

4. **Execute the Guard** -- Call `guard(model=..., messages=..., **strategy_kwargs)`. The Guard invokes the LLM, parses the response, validates it, and re-asks if validation fails.

5. **Consume the output** -- Access `result.validated_output` (a Python dict) or convert it back to a Pydantic model with `YourModel(**result.validated_output)`.

### Adding a Custom Schema

Create a new Pydantic model in `src/schemas/models.py`:

```python
class Invoice(BaseModel):
    vendor: str = Field(description="Vendor or company name.")
    total: float = Field(description="Total amount in USD.")
    line_items: List[str] = Field(description="List of items.")
```

Then register it in `scripts/generate.py`'s `SCHEMAS` dict and `DEFAULT_PROMPTS`.

### Comparing Strategies

Run the same extraction with all three strategies to see differences:

```bash
python scripts/compare_strategies.py \
    --input "John Doe, 32, engineer in NYC, loves chess and running" \
    --schema customer_profile
```

---

## Development

### Running Tests

```bash
pip install pytest
pytest tests/ -v
```

### Code Style

The project uses standard Python conventions: type hints on all function signatures, docstrings on public APIs, and logging instead of print statements.

---

## References

- [Guardrails AI Documentation](https://www.guardrailsai.com/docs)
- [Guardrails GitHub Repository](https://github.com/guardrails-ai/guardrails)
- [Pydantic Documentation](https://docs.pydantic.dev)
- [OpenAI Function Calling](https://platform.openai.com/docs/guides/function-calling)

---

## License

MIT
