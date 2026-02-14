#!/usr/bin/env python3
"""Compare structured output strategies side by side.

Runs the same extraction task using all three strategies (function calling,
JSON mode, prompt suffix) and displays the results for comparison.

Usage:
    python scripts/compare_strategies.py \\
        --input "John Doe, 32, software engineer in San Francisco"

    python scripts/compare_strategies.py \\
        --input "Great laptop! 5 stars. Fast and lightweight." \\
        --schema product_review

Environment Variables:
    OPENAI_API_KEY: Required. Your OpenAI API key.
"""

import argparse
import json
import logging
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.generate import SCHEMAS, run_generation

logger = logging.getLogger(__name__)

STRATEGIES = ["function_calling", "json_mode", "prompt_suffix"]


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
        help="Schema to use (default: customer_profile).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="gpt-4o-mini",
        help="LLM model to use (default: gpt-4o-mini).",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

    if not os.environ.get("OPENAI_API_KEY"):
        logger.error("OPENAI_API_KEY environment variable is not set.")
        sys.exit(1)

    print(f"\nInput: {args.input}")
    print(f"Schema: {args.schema}")
    print(f"Model: {args.model}")
    print("=" * 60)

    for strategy in STRATEGIES:
        print(f"\n--- Strategy: {strategy} ---")
        try:
            result = run_generation(
                input_text=args.input,
                schema_name=args.schema,
                model=args.model,
                strategy_name=strategy,
            )
            if result:
                print(json.dumps(result, indent=2, default=str))
            else:
                print("  [FAILED] No validated output returned.")
        except Exception:
            logger.exception("Strategy %s failed", strategy)
            print(f"  [ERROR] Strategy {strategy} raised an exception.")

    print("\n" + "=" * 60)
    print("Comparison complete.")


if __name__ == "__main__":
    main()
