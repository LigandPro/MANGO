"""
SMILES repetition memory for REINVENT RL.

Tracks canonical SMILES occurrence counts and applies penalties for repeated
molecules to discourage mode collapse.
"""

from collections import OrderedDict
from collections.abc import Callable

import numpy as np
from rdkit import Chem


class SmilesRepetitionMemory:
    """
    Memory of generated canonical SMILES with LRU eviction.

    The penalty multiplier is computed as:
        penalty = 1 / (1 + weight * count)
    where count is the number of past occurrences of the same canonical SMILES.
    """

    def __init__(
        self,
        capacity: int = 10000,
        weight: float = 0.1,
        to_smiles_fn: Callable[[str], str] | None = None,
    ):
        """
        Initialize repetition memory.

        Args:
            capacity: Maximum number of unique canonical SMILES to track
            weight: Penalty weight in inverse-linear formula
            to_smiles_fn: Optional converter from an arbitrary representation
                (e.g., SELFIES/AIS) to SMILES.
        """
        if capacity <= 0:
            raise ValueError(f"capacity must be > 0, got {capacity}")
        if weight < 0:
            raise ValueError(f"weight must be >= 0, got {weight}")

        self.capacity = capacity
        self.weight = weight
        self.to_smiles_fn = to_smiles_fn
        self.smiles_counts: dict[str, int] = {}
        self._lru: OrderedDict[str, None] = OrderedDict()
        self.total_molecules = 0
        self.total_evictions = 0

    def _canonicalize_smiles(self, molecule_text: str) -> str | None:
        """
        Convert molecule text to canonical SMILES.

        Args:
            molecule_text: Input molecular string, usually SMILES

        Returns:
            Canonical SMILES, or None if conversion fails
        """
        try:
            mol = Chem.MolFromSmiles(molecule_text)
            if mol is not None:
                return Chem.MolToSmiles(mol, canonical=True)

            # Fallback path for non-SMILES representations.
            if self.to_smiles_fn is None:
                return None
            smiles = self.to_smiles_fn(molecule_text)
            if not smiles:
                return None
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                return None
            return Chem.MolToSmiles(mol, canonical=True)
        except Exception:
            return None

    def _touch(self, canonical_smiles: str) -> None:
        """
        Mark a key as most recently used.

        Args:
            canonical_smiles: Canonical SMILES key
        """
        self._lru.pop(canonical_smiles, None)
        self._lru[canonical_smiles] = None

    def _evict_if_needed(self) -> None:
        """Evict least recently used keys until within capacity."""
        while len(self.smiles_counts) > self.capacity:
            oldest_key, _ = self._lru.popitem(last=False)
            self.smiles_counts.pop(oldest_key, None)
            self.total_evictions += 1

    def get_penalty(self, smiles_list: list[str | None]) -> np.ndarray:
        """
        Compute multiplicative penalties for a batch using past counts only.

        Args:
            smiles_list: List of SMILES strings

        Returns:
            Penalty multipliers in (0, 1]
        """
        penalties = np.ones(len(smiles_list), dtype=np.float32)
        for i, smiles in enumerate(smiles_list):
            if smiles is None:
                continue

            canonical_smiles = self._canonicalize_smiles(smiles)
            if canonical_smiles is None:
                continue

            count = self.smiles_counts.get(canonical_smiles, 0)
            penalties[i] = 1.0 / (1.0 + self.weight * float(count))
        return penalties

    def update(self, smiles_list: list[str | None]) -> int:
        """
        Update counts and LRU state with generated molecules.

        Args:
            smiles_list: List of SMILES strings

        Returns:
            Number of newly added canonical SMILES keys
        """
        num_new = 0
        for smiles in smiles_list:
            if smiles is None:
                continue

            canonical_smiles = self._canonicalize_smiles(smiles)
            if canonical_smiles is None:
                continue

            if canonical_smiles not in self.smiles_counts:
                num_new += 1
                self.smiles_counts[canonical_smiles] = 0

            self.smiles_counts[canonical_smiles] += 1
            self.total_molecules += 1
            self._touch(canonical_smiles)
            self._evict_if_needed()

        return num_new

    def get_statistics(self) -> dict[str, float]:
        """
        Get memory statistics.

        Returns:
            Dictionary with cache and count statistics
        """
        if not self.smiles_counts:
            return {
                "cache_size": 0.0,
                "total_molecules": float(self.total_molecules),
                "mean_count": 0.0,
                "max_count": 0.0,
                "min_count": 0.0,
                "total_evictions": float(self.total_evictions),
            }

        counts = list(self.smiles_counts.values())
        return {
            "cache_size": float(len(self.smiles_counts)),
            "total_molecules": float(self.total_molecules),
            "mean_count": float(np.mean(counts)),
            "max_count": float(np.max(counts)),
            "min_count": float(np.min(counts)),
            "total_evictions": float(self.total_evictions),
        }

    def clear(self) -> None:
        """Clear all memory state."""
        self.smiles_counts.clear()
        self._lru.clear()
        self.total_molecules = 0
        self.total_evictions = 0

    def __len__(self) -> int:
        """Return number of unique canonical SMILES in memory."""
        return len(self.smiles_counts)

    def __repr__(self) -> str:
        return (
            "SmilesRepetitionMemory("
            f"capacity={self.capacity}, "
            f"weight={self.weight}, "
            f"cache_size={len(self.smiles_counts)}, "
            f"total_molecules={self.total_molecules})"
        )
