"""
Experience replay for REINVENT RL.

Maintains a buffer of high-scoring molecules that can be re-sampled
during training to prevent catastrophic forgetting and maintain diversity.
"""

import random

import numpy as np
from rdkit import Chem


class ExperienceReplay:
    """
    Experience replay buffer for high-scoring molecules.

    Stores unique molecules that achieve high rewards and periodically re-samples
    them for additional training. This helps:
    - Prevent catastrophic forgetting of good solutions
    - Maintain diversity in the generated population
    - Stabilize training by revisiting successful examples

    New molecules must pass the configured per-batch score percentile. Existing
    molecules always receive their latest score, and the buffer retains the
    global top-K unique molecules by score.

    Example:
        replay = ExperienceReplay(capacity=1000, score_threshold=0.8)

        # Update with new batch
        replay.update(smiles_list, scores)

        # Sample high-scoring molecules and their stored scores
        replay_experiences = replay.sample(n=32)
    """

    def __init__(
        self,
        capacity: int = 1000,
        score_threshold: float = 0.8,
        sampling_strategy: str = "uniform",
    ):
        """
        Initialize experience replay buffer.

        Args:
            capacity: Maximum number of unique molecules to store
            score_threshold: Percentile threshold for admitting new molecules (0-1)
                           e.g., 0.8 means admit the top 20% by score
            sampling_strategy: How to sample from buffer ("uniform" or "weighted")
        """
        self.capacity = capacity
        self.score_threshold = score_threshold
        self.sampling_strategy = sampling_strategy

        # Canonical SMILES -> (latest observed SMILES, latest score).
        # A regular dict preserves insertion order, which provides stable
        # tie-breaking when pruning entries with equal scores.
        self.buffer: dict[str, tuple[str, float]] = {}

        # Track statistics
        self.total_updates = 0
        self.total_added = 0

    def update(
        self, smiles_list: list[str | None], scores: list[float] | np.ndarray
    ) -> int:
        """
        Update the buffer with new molecules and scores.

        New molecules must meet the batch percentile threshold. Existing
        molecules are refreshed with their latest score regardless of the
        threshold. The buffer then retains the globally highest-scoring unique
        molecules up to its capacity.

        Args:
            smiles_list: List of SMILES strings
            scores: Corresponding scores (same length as smiles_list)

        Returns:
            Number of newly admitted canonical molecules retained after pruning
        """
        self.total_updates += 1

        if isinstance(scores, np.ndarray):
            scores = scores.tolist()

        # Canonical SMILES define molecular identity while the latest original
        # string is retained for conversion back to the model representation.
        valid_pairs: list[tuple[str, str, float]] = []
        for smiles, score in zip(smiles_list, scores, strict=True):
            if smiles is None:
                continue
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                continue
            canonical_smiles = Chem.MolToSmiles(mol, canonical=True)
            valid_pairs.append((canonical_smiles, smiles, float(score)))

        if not valid_pairs:
            return 0

        valid_scores = [score for _, _, score in valid_pairs]
        threshold_value = np.percentile(valid_scores, self.score_threshold * 100)

        previous_keys = set(self.buffer)
        for canonical_smiles, smiles, score in valid_pairs:
            if canonical_smiles in self.buffer or score >= threshold_value:
                # Existing experiences are always refreshed, even below the
                # admission percentile, so newer diversity penalties can
                # lower their rank and eventually evict them.
                self.buffer[canonical_smiles] = (smiles, score)

        # Keep the globally highest-scoring unique molecules. Sorting is stable,
        # so existing insertion order resolves ties deterministically.
        if len(self.buffer) > self.capacity:
            top_entries = sorted(
                self.buffer.items(), key=lambda item: item[1][1], reverse=True
            )[: self.capacity]
            self.buffer = dict(top_entries)

        added = len(set(self.buffer) - previous_keys)
        self.total_added += added
        return added

    def sample(self, n: int) -> list[tuple[str, float]]:
        """
        Sample experiences from the buffer.

        Args:
            n: Number of experiences to sample

        Returns:
            List of ``(SMILES, score)`` pairs (may be shorter than n if the
            buffer is small)
        """
        if not self.buffer:
            return []

        n = min(n, len(self.buffer))
        experiences = list(self.buffer.values())

        if self.sampling_strategy == "uniform":
            sampled = random.sample(experiences, n)
        elif self.sampling_strategy == "weighted":
            _, scores = zip(*experiences, strict=True)
            scores = np.array(scores, dtype=np.float64)
            # Add small epsilon so every entry has non-zero probability;
            # otherwise rng.choice(..., replace=False, p=probs) can fail when
            # fewer than n entries have non-zero probability.
            eps = 1e-10
            probs = (scores + eps) / (scores.sum() + len(scores) * eps)
            rng = np.random.default_rng()
            indices = rng.choice(len(experiences), size=n, replace=False, p=probs)
            sampled = [experiences[i] for i in indices]
        else:
            raise ValueError(
                f"Unknown sampling strategy: {self.sampling_strategy}. "
                f"Use 'uniform' or 'weighted'"
            )

        return sampled

    def get_statistics(self) -> dict[str, float]:
        """
        Get buffer statistics.

        Returns:
            Dictionary with buffer size, average score, etc.
        """
        if not self.buffer:
            return {
                "size": 0,
                "mean_score": 0.0,
                "max_score": 0.0,
                "min_score": 0.0,
                "total_updates": self.total_updates,
                "total_added": self.total_added,
            }

        scores = [score for _, score in self.buffer.values()]
        return {
            "size": len(self.buffer),
            "mean_score": float(np.mean(scores)),
            "max_score": float(np.max(scores)),
            "min_score": float(np.min(scores)),
            "total_updates": self.total_updates,
            "total_added": self.total_added,
        }

    def clear(self) -> None:
        """Clear the buffer."""
        self.buffer.clear()
        self.total_updates = 0
        self.total_added = 0

    def __len__(self) -> int:
        """Get current buffer size."""
        return len(self.buffer)

    def __repr__(self) -> str:
        return (
            f"ExperienceReplay(capacity={self.capacity}, "
            f"size={len(self.buffer)}, "
            f"threshold={self.score_threshold})"
        )
