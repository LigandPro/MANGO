"""Tokenizers package for molecular string representations."""

from .factory import RepresentationType, TokenizationType, TokenizerFactory
from .modifiers import (
    IdentityModifier,
    RandomAISModifier,
    RandomSELFIESModifier,
    RandomSmilesModifier,
    StringModifier,
)
from .representations import (
    AtomInSmilesRepresentation,
    MolecularRepresentation,
    SELFIESRepresentation,
    SMILESRepresentation,
)
from .smiles_tokenizers import AtomWiseTokenizer
from .strategies import (
    AtomWiseTokenization,
    BPETokenization,
    CharacterTokenization,
    TokenizationStrategy,
)
from .tokenizer import MolecularTokenizer

__all__ = [
    # Legacy (for backward compatibility)
    "AtomWiseTokenizer",
    # New architecture
    "MolecularTokenizer",
    "TokenizerFactory",
    "RepresentationType",
    "TokenizationType",
    # Representations
    "MolecularRepresentation",
    "SMILESRepresentation",
    "SELFIESRepresentation",
    "AtomInSmilesRepresentation",
    # Strategies
    "TokenizationStrategy",
    "AtomWiseTokenization",
    "BPETokenization",
    "CharacterTokenization",
    # Modifiers
    "StringModifier",
    "IdentityModifier",
    "RandomSmilesModifier",
    "RandomSELFIESModifier",
    "RandomAISModifier",
]
