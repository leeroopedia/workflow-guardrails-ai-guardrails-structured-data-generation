"""Guard creation and configuration.

This module handles creating Guard instances from Pydantic models
and configuring them with validators and execution options.
"""

from src.guard.factory import create_guard

__all__ = ["create_guard"]
