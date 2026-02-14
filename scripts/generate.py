#!/usr/bin/env python3
"""Generate structured data from an LLM using Guardrails.

This is the main entry point for the Structured Data Generation workflow.
It demonstrates the full pipeline: define schema, create guard, select
strategy, execute, and consume output.

Usage:
    # Basic usage with default settings
    python scripts/generate.py --input "John Doe, age 32, lives in NYC"

    # Specify a different model
    python scripts/generate.py --input "..." --model gpt-4o

    # Use JSON mode instead of function calling
    python scripts/generate.py --input "..." --strategy json_mode

    # Use a specific schema
    python scripts/generate.py --input "..." --schema product_review

    # Load config from file
    python scripts/generate.py --input "..." --config config/default.yaml

    # Show all options
    python scripts/generate.py --help

Environment Variables:
    OPENAI_API_KEY: Required. Your OpenAI API key.
"""

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.guard.factory import create_guard
from src.output.consumer import consume_outcome, outcome_to_model
from src.schemas.models import (
    CustomerProfile,
    MeetingNotes,
    ProductReview,
)
from src.strategies.selector import Strategy, StrategySelector

logger = logging.getLogger(__name__)

# Available schemas mapped by name
SCHEMAS = {
    "customer_profile": CustomerProfile,
    "product_review": ProductReview,
    "meeting_notes": MeetingNotes,
}

# Default prompts for each schema
DEFAULT_PROMPTS = {
    "customer_profile": (
        "Extract a structured customer profile from the following text.\n\n"
        "Text: {input_text}\n\n"
        "Return the information as a structured JSON object."
    ),
    "product_review": (
        "Extract a structured product review from the following text.\n\n"
        "Text: {input_text}\n\n"
        "Return the review details as a structured JSON object."
    ),
    "meeting_notes": (
        "Extract structured meeting notes from the following text.\n\n"
        "Text: {input_text}\n\n"
        "Return the meeting information as a structured JSON object."
    ),
}


def load_config(config_path: Optional[str]) -> Dict[str, Any]:
    """Load configuration from a YAML file.

    Args:
        config_path: Path to YAML config file, or None for defaults.

    Returns:
        Configuration dictionary.
    """
    if config_path and Path(config_path).exists():
        with open(config_path) as f:
            return yaml.safe_load(f)
    return {}


def setup_logging(level: str = "INFO", fmt: Optional[str] = None) -> None:
    """Configure logging for the application.

    Args:
        level: Log level name (DEBUG, INFO, WARNING, ERROR).
        fmt: Optional log format string.
    """
    log_format = fmt or "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
    logging.basicConfig(level=getattr(logging, level.upper()), format=log_format)


def run_generation(
    input_text: str,
    schema_name: str = "customer_profile",
    model: str = "gpt-4o-mini",
    strategy_name: str = "function_calling",
    num_reasks: int = 1,
    temperature: float = 0.0,
) -> Optional[Dict[str, Any]]:
    """Run the structured data generation pipeline.

    This function executes the complete workflow:
    1. Selects the Pydantic schema
    2. Creates a Guard from the schema
    3. Configures the output strategy
    4. Executes the Guard with the LLM
    5. Returns the validated output

    Args:
        input_text: The text to extract structured data from.
        schema_name: Name of the schema to use (see SCHEMAS dict).
        model: LLM model identifier (e.g., "gpt-4o-mini").
        strategy_name: Output strategy ("function_calling", "json_mode",
            or "prompt_suffix").
        num_reasks: Maximum re-ask attempts on validation failure.
        temperature: LLM sampling temperature.

    Returns:
        Validated output dictionary, or None if generation failed.
    """
    # Step 1: Select the Pydantic model
    if schema_name not in SCHEMAS:
        logger.error(
            "Unknown schema '%s'. Available: %s",
            schema_name,
            list(SCHEMAS.keys()),
        )
        return None

    model_class = SCHEMAS[schema_name]
    logger.info("Using schema: %s (%s)", schema_name, model_class.__name__)

    # Step 2: Create Guard from Pydantic model
    guard = create_guard(
        output_class=model_class,
        name=f"structured-gen-{schema_name}",
        description=f"Structured generation for {schema_name}",
    )

    # Step 3: Select and configure the output strategy
    strategy = Strategy(strategy_name)
    selector = StrategySelector(guard)
    strategy_kwargs = selector.build_kwargs(strategy)

    # Build messages
    prompt_template = DEFAULT_PROMPTS[schema_name]
    messages = [
        {
            "role": "user",
            "content": prompt_template.format(input_text=input_text),
        }
    ]

    # Step 4: Execute the Guard
    logger.info(
        "Executing guard: model=%s, strategy=%s, num_reasks=%d",
        model,
        strategy_name,
        num_reasks,
    )
    outcome = guard(
        model=model,
        messages=messages,
        num_reasks=num_reasks,
        temperature=temperature,
        **strategy_kwargs,
    )

    # Step 5: Consume the output
    logger.info(
        "Generation complete: validation_passed=%s", outcome.validation_passed
    )

    result = consume_outcome(outcome)
    if result:
        # Also demonstrate Pydantic model instantiation
        instance = outcome_to_model(outcome, model_class)
        if instance:
            logger.info("Successfully instantiated %s", model_class.__name__)

    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Input text to extract structured data from.",
    )
    parser.add_argument(
        "--schema",
        type=str,
        default="customer_profile",
        choices=list(SCHEMAS.keys()),
        help="Schema to use for structured output (default: customer_profile).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="LLM model to use (default: from config or gpt-4o-mini).",
    )
    parser.add_argument(
        "--strategy",
        type=str,
        default=None,
        choices=["function_calling", "json_mode", "prompt_suffix"],
        help="Structured output strategy (default: from config or function_calling).",
    )
    parser.add_argument(
        "--num-reasks",
        type=int,
        default=None,
        help="Max re-ask attempts on validation failure (default: 1).",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="LLM sampling temperature (default: 0.0).",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/default.yaml",
        help="Path to YAML configuration file.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Path to write JSON output to (default: stdout).",
    )
    args = parser.parse_args()

    # Load config and merge with CLI args
    config = load_config(args.config)
    llm_config = config.get("llm", {})
    guard_config = config.get("guard", {})
    log_config = config.get("logging", {})

    setup_logging(
        level=log_config.get("level", "INFO"),
        fmt=log_config.get("format"),
    )

    # CLI args override config file
    model = args.model or llm_config.get("model", "gpt-4o-mini")
    strategy = args.strategy or config.get("strategy", "function_calling")
    num_reasks = (
        args.num_reasks
        if args.num_reasks is not None
        else guard_config.get("num_reasks", 1)
    )
    temperature = (
        args.temperature
        if args.temperature is not None
        else llm_config.get("temperature", 0.0)
    )

    # Check for API key
    if not os.environ.get("OPENAI_API_KEY"):
        logger.error(
            "OPENAI_API_KEY environment variable is not set. "
            "Set it with: export OPENAI_API_KEY='your-key-here'"
        )
        sys.exit(1)

    # Run the pipeline
    result = run_generation(
        input_text=args.input,
        schema_name=args.schema,
        model=model,
        strategy_name=strategy,
        num_reasks=num_reasks,
        temperature=temperature,
    )

    if result is None:
        logger.error("Structured data generation failed.")
        sys.exit(1)

    # Output result
    output_json = json.dumps(result, indent=2, default=str)
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(output_json)
        logger.info("Output written to %s", args.output)
    else:
        print(output_json)


if __name__ == "__main__":
    main()
