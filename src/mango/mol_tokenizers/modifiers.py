"""String modifier layer: optional augmentation before tokenization."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from random import random

import deepsmiles as ds
import selfies as sf
from rdkit import Chem


@dataclass(frozen=True)
class ModificationTrace:
    """Observable result of applying a string modifier."""

    output: str
    attempted: bool
    succeeded: bool
    unchanged: bool
    fallback_used: bool
    error_type: str | None = None
    error_message: str | None = None


class StringModifier(ABC):
    """Base class for optional molecular-string transformations."""

    @abstractmethod
    def modify(self, string: str) -> str:
        """Transform a molecular string."""

    def modify_with_trace(self, string: str) -> ModificationTrace:
        """Apply the modifier and return diagnostic metadata."""
        output = self.modify(string)
        return ModificationTrace(output, True, True, output == string, False)


def _skipped(string: str) -> ModificationTrace:
    return ModificationTrace(string, False, False, True, False)


def _success(original: str, output: str) -> ModificationTrace:
    return ModificationTrace(output, True, True, output == original, False)


def _failure(
    original: str, error: Exception | str, output: str | None = None
) -> ModificationTrace:
    actual_output = original if output is None else output
    if isinstance(error, Exception):
        error_type = type(error).__name__
        error_message = str(error)
    else:
        error_type = error
        error_message = None
    return ModificationTrace(
        output=actual_output,
        attempted=True,
        succeeded=False,
        unchanged=actual_output == original,
        fallback_used=actual_output == original,
        error_type=error_type,
        error_message=error_message,
    )


class IdentityModifier(StringModifier):
    """No-op modifier."""

    def modify(self, string: str) -> str:
        """Return the input unchanged."""
        return string

    def modify_with_trace(self, string: str) -> ModificationTrace:
        """Return an explicit no-op trace."""
        return _skipped(string)


class _RandomModifier(StringModifier):
    """Shared probability validation for stochastic modifiers."""

    def __init__(self, prob: float = 1.0):
        if not 0.0 <= prob <= 1.0:
            raise ValueError(f"Probability must be between 0.0 and 1.0, got {prob}")
        self.prob = prob

    def _should_skip(self) -> bool:
        return random() > self.prob


class RandomSmilesModifier(_RandomModifier):
    """Generate random non-canonical SMILES."""

    def modify(self, smiles: str) -> str:
        """Randomize SMILES, preserving historical fallback behavior."""
        return self.modify_with_trace(smiles).output

    def modify_with_trace(self, smiles: str) -> ModificationTrace:
        """Randomize SMILES and expose skip/fallback outcomes."""
        if self._should_skip():
            return _skipped(smiles)
        try:
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                return _failure(smiles, "InvalidSMILES")
            return _success(smiles, Chem.MolToSmiles(mol, doRandom=True))
        except Exception as error:
            return _failure(smiles, error)


class RandomSELFIESModifier(_RandomModifier):
    """Generate randomized SELFIES through random SMILES."""

    def modify(self, selfies_str: str) -> str:
        """Randomize SELFIES, preserving historical fallback behavior."""
        return self.modify_with_trace(selfies_str).output

    def modify_with_trace(self, selfies_str: str) -> ModificationTrace:
        """Randomize SELFIES and expose skip/fallback outcomes."""
        if self._should_skip():
            return _skipped(selfies_str)
        try:
            smiles = sf.decoder(selfies_str)
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                # Historical behavior returns decoded SMILES in this branch.
                return _failure(selfies_str, "InvalidDecodedSMILES", output=smiles)
            random_smiles = Chem.MolToSmiles(mol, doRandom=True)
            return _success(selfies_str, sf.encoder(random_smiles))
        except Exception as error:
            return _failure(selfies_str, error)


class RandomAISModifier(_RandomModifier):
    """Generate randomized Atom-in-SMILES through random SMILES."""

    def __init__(self, prob: float = 1.0, representation=None):
        super().__init__(prob)
        if representation is None:
            from mango.mol_tokenizers.representations import AtomInSmilesRepresentation

            representation = AtomInSmilesRepresentation()
        self.representation = representation

    def modify(self, ais_string: str) -> str:
        """Randomize AIS, preserving historical fallback behavior."""
        return self.modify_with_trace(ais_string).output

    def modify_with_trace(self, ais_string: str) -> ModificationTrace:
        """Randomize AIS and expose skip/fallback outcomes."""
        if self._should_skip():
            return _skipped(ais_string)
        try:
            return _success(ais_string, self.representation.randomize(ais_string))
        except Exception as error:
            return _failure(ais_string, error)


class RandomDeepSmilesModifier(_RandomModifier):
    """Generate randomized DeepSMILES through random SMILES."""

    def __init__(self, prob: float = 1.0):
        super().__init__(prob)
        self.converter = ds.Converter(rings=True, branches=True)

    def modify(self, deepsmiles_string: str) -> str:
        """Randomize DeepSMILES, preserving historical fallback behavior."""
        return self.modify_with_trace(deepsmiles_string).output

    def modify_with_trace(self, deepsmiles_string: str) -> ModificationTrace:
        """Randomize DeepSMILES and expose skip/fallback outcomes."""
        if self._should_skip():
            return _skipped(deepsmiles_string)
        try:
            smiles = self.converter.decode(deepsmiles_string)
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                return _failure(deepsmiles_string, "InvalidDecodedSMILES")
            random_smiles = Chem.MolToSmiles(mol, doRandom=True)
            return _success(deepsmiles_string, self.converter.encode(random_smiles))
        except Exception as error:
            return _failure(deepsmiles_string, error)


class RandomSafeModifier(_RandomModifier):
    """Generate randomized SAFE through random SMILES."""

    def __init__(self, prob: float = 1.0):
        super().__init__(prob)
        from safe.converter import SAFEConverter

        self._converter = SAFEConverter(slicer="brics", ignore_stereo=True)

    def modify(self, safe_string: str) -> str:
        """Randomize SAFE, preserving historical fallback behavior."""
        return self.modify_with_trace(safe_string).output

    def modify_with_trace(self, safe_string: str) -> ModificationTrace:
        """Randomize SAFE and expose skip/fallback outcomes."""
        if self._should_skip():
            return _skipped(safe_string)
        try:
            smiles = self._converter.decoder(safe_string)
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                return _failure(safe_string, "InvalidDecodedSMILES")
            random_smiles = Chem.MolToSmiles(mol, doRandom=True)
            random_safe = self._converter.encoder(random_smiles, allow_empty=True)
            return _success(safe_string, random_safe)
        except Exception as error:
            return _failure(safe_string, error)
