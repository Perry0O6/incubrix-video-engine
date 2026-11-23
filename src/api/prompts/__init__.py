"""Prompt-to-operation engine package (M8.2)."""

from __future__ import annotations

from api.prompts.base import InstructionProposal, PromptProvider, ProposalKind
from api.prompts.mock import DeterministicMockPromptProvider

__all__ = [
    "DeterministicMockPromptProvider",
    "InstructionProposal",
    "PromptProvider",
    "ProposalKind",
]
