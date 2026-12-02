"""
Diversity filters for REINVENT RL.

This module provides mechanisms to maintain diversity during generation:
- ExperienceReplay: Stores and re-samples high-scoring molecules
- ScaffoldMemory: Penalizes over-represented scaffolds
- SmilesRepetitionMemory: Penalizes repeated molecules by canonical SMILES

Usage:
    from mango.RL.diversity import (
        ExperienceReplay,
        ScaffoldMemory,
        SmilesRepetitionMemory,
    )

    replay = ExperienceReplay(capacity=1000, score_threshold=0.8)
    memory = ScaffoldMemory(capacity=500, penalty_strength=0.5)
"""

from .experience_replay import ExperienceReplay
from .scaffold_memory import ScaffoldMemory
from .smiles_repetition_memory import SmilesRepetitionMemory

__all__ = [
    "ExperienceReplay",
    "ScaffoldMemory",
    "SmilesRepetitionMemory",
]
