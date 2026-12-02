"""
Scaffold memory for REINVENT RL.

Tracks molecular scaffolds to prevent over-exploitation of specific
structural motifs and encourage structural diversity.
"""

from collections import defaultdict

import numpy as np
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold


class ScaffoldMemory:
    """
    Memory of molecular scaffolds to encourage structural diversity.

    Tracks how often each Murcko scaffold appears during generation
    and applies penalties to over-represented scaffolds. This prevents
    the agent from exploiting a single high-scoring scaffold and
    encourages exploration of diverse chemical space.

    Penalty is computed as: 1 / (1 + count/threshold)^strength

    Example:
        memory = ScaffoldMemory(capacity=500, penalty_strength=0.5)

        # Get penalties for current batch
        penalties = memory.get_penalty(smiles_list)
        adjusted_scores = base_scores * penalties

        # Update memory with generated molecules
        memory.update(smiles_list)
    """

    def __init__(
        self,
        capacity: int = 500,
        penalty_strength: float = 0.5,
        penalty_threshold: int = 5,
    ):
        """
        Initialize scaffold memory.

        Args:
            capacity: Maximum number of unique scaffolds to track
            penalty_strength: Exponent for penalty function (higher = stronger penalty)
            penalty_threshold: Count at which penalty starts (scaffolds seen <= threshold
                             receive no penalty)
        """
        self.capacity = capacity
        self.penalty_strength = penalty_strength
        self.penalty_threshold = penalty_threshold

        # Track scaffold counts
        self.scaffold_counts: dict[str, int] = defaultdict(int)

        # Track total molecules processed
        self.total_molecules = 0

    def _get_scaffold(self, smiles: str) -> str | None:
        """
        Extract Murcko scaffold from SMILES.

        Args:
            smiles: SMILES string

        Returns:
            Canonical SMILES of Murcko scaffold, or None if extraction fails
        """
        try:
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                return None

            scaffold = MurckoScaffold.GetScaffoldForMol(mol)
            if scaffold is None:
                return None

            return Chem.MolToSmiles(scaffold, canonical=True)
        except Exception:
            return None

    def get_penalty(self, smiles_list: list[str | None]) -> np.ndarray:
        """
        Compute scaffold penalties for a batch of molecules.

        Molecules with over-represented scaffolds receive penalties < 1.0,
        while molecules with novel or rare scaffolds receive penalty = 1.0
        (no penalty).

        Args:
            smiles_list: List of SMILES strings (may contain None)

        Returns:
            Array of penalty multipliers in (0, 1]
        """
        penalties = np.ones(len(smiles_list), dtype=np.float32)

        for i, smiles in enumerate(smiles_list):
            if smiles is None:
                penalties[i] = (
                    1.0  # No penalty for invalid (already penalized by reward)
                )
                continue

            scaffold = self._get_scaffold(smiles)
            if scaffold is None:
                penalties[i] = 1.0
                continue

            count = self.scaffold_counts.get(scaffold, 0)

            # Apply penalty if count exceeds threshold
            if count > self.penalty_threshold:
                # Penalty function: 1 / (1 + (count - threshold) / threshold)^strength
                # This gives smooth decay as count increases
                normalized_count = (
                    count - self.penalty_threshold
                ) / self.penalty_threshold
                penalties[i] = 1.0 / ((1.0 + normalized_count) ** self.penalty_strength)

        return penalties

    def update(self, smiles_list: list[str | None]) -> int:
        """
        Update scaffold memory with new molecules.

        Args:
            smiles_list: List of SMILES strings (may contain None)

        Returns:
            Number of unique scaffolds added/updated
        """
        updated = 0

        for smiles in smiles_list:
            if smiles is None:
                continue

            scaffold = self._get_scaffold(smiles)
            if scaffold is None:
                continue

            # Update count (defaultdict returns 0 for new scaffolds)
            old_count = self.scaffold_counts[scaffold]
            self.scaffold_counts[scaffold] += 1
            self.total_molecules += 1

            # Track new unique scaffolds
            if old_count == 0:
                updated += 1

        # Prune if capacity exceeded
        if len(self.scaffold_counts) > self.capacity:
            self._prune_scaffolds()

        return updated

    def _prune_scaffolds(self) -> None:
        """
        Remove least common scaffolds to stay within capacity.

        Keeps the most frequently seen scaffolds up to capacity.
        """
        # Sort scaffolds by count (descending)
        sorted_scaffolds = sorted(
            self.scaffold_counts.items(), key=lambda x: x[1], reverse=True
        )

        # Keep top capacity and convert back to defaultdict
        self.scaffold_counts = defaultdict(int, sorted_scaffolds[: self.capacity])

    def get_statistics(self) -> dict[str, float]:
        """
        Get scaffold memory statistics.

        Returns:
            Dictionary with number of unique scaffolds, average count, etc.
        """
        if not self.scaffold_counts:
            return {
                "num_unique_scaffolds": 0,
                "total_molecules": self.total_molecules,
                "mean_count": 0.0,
                "max_count": 0,
                "min_count": 0,
            }

        counts = list(self.scaffold_counts.values())
        return {
            "num_unique_scaffolds": len(self.scaffold_counts),
            "total_molecules": self.total_molecules,
            "mean_count": float(np.mean(counts)),
            "max_count": int(np.max(counts)),
            "min_count": int(np.min(counts)),
        }

    def get_top_scaffolds(self, n: int = 10) -> list[tuple[str, int]]:
        """
        Get the most common scaffolds.

        Args:
            n: Number of top scaffolds to return

        Returns:
            List of (scaffold_smiles, count) tuples
        """
        sorted_scaffolds = sorted(
            self.scaffold_counts.items(), key=lambda x: x[1], reverse=True
        )
        return sorted_scaffolds[:n]

    def clear(self) -> None:
        """Clear scaffold memory."""
        self.scaffold_counts.clear()
        self.total_molecules = 0

    def __len__(self) -> int:
        """Get number of unique scaffolds tracked."""
        return len(self.scaffold_counts)

    def __repr__(self) -> str:
        return (
            f"ScaffoldMemory(capacity={self.capacity}, "
            f"unique_scaffolds={len(self.scaffold_counts)}, "
            f"total_molecules={self.total_molecules})"
        )
