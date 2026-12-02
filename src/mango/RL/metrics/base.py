"""
Base classes for molecular metrics in REINVENT RL.

All metrics inherit from Metric or BatchMetric and compute raw scores
that are then transformed by modifiers and weighted for the final reward.
"""

import os
from abc import ABC, abstractmethod
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

import numpy as np


def resolve_n_jobs(n_jobs: int) -> int:
    """Resolve n_jobs value: -1 means all cores, otherwise clamp to >= 1."""
    return (os.cpu_count() or 4) if n_jobs == -1 else max(n_jobs, 1)


def parallel_score(
    smiles_list: list[str | None],
    score_fn: Callable[[str | None], float],
    n_jobs: int,
) -> np.ndarray:
    """Parallelize a per-molecule scoring function across threads.

    RDKit's C++ code releases the GIL, so threads achieve true
    parallelism for cheminformatics operations.

    Args:
        smiles_list: Batch of SMILES to score
        score_fn: Function mapping a single SMILES to a float score
        n_jobs: Thread count (1 = sequential fallback)

    Returns:
        Array of scores with shape (len(smiles_list),)
    """
    if n_jobs <= 1 or len(smiles_list) <= 1:
        return np.array([score_fn(s) for s in smiles_list], dtype=np.float32)
    with ThreadPoolExecutor(max_workers=n_jobs) as pool:
        results = list(pool.map(score_fn, smiles_list))
    return np.array(results, dtype=np.float32)


class Metric(ABC):
    """
    Abstract base class for molecular metrics.

    Metrics compute raw numerical scores for molecules. These scores are then
    transformed by modifiers (e.g., thresholds, scaling) and weighted to
    produce the final reward signal.

    Subclasses must implement:
    - compute(): Calculate metric values for a batch of SMILES
    - name property: Unique identifier for registry
    """

    @abstractmethod
    def compute(self, smiles_list: list[str | None]) -> np.ndarray:
        """
        Compute raw metric values for a batch of molecules.

        Args:
            smiles_list: List of SMILES strings (may contain None for invalid molecules)

        Returns:
            Array of metric values with shape (len(smiles_list),).
            Invalid molecules should receive a penalty value (e.g., 0.0 or -1.0).
        """

    @property
    @abstractmethod
    def name(self) -> str:
        """
        Unique identifier for this metric (used for registry lookup).

        Returns:
            Metric name (e.g., "qed", "mol_logp", "tanimoto_similarity")
        """

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}()"


class BatchMetric(Metric):
    """
    Base class for metrics that require batch context.

    Some metrics like uniqueness need information about other molecules
    in the batch to compute their scores. These metrics inherit from
    BatchMetric to signal this requirement.

    The compute() method receives the full batch and can use cross-molecule
    information for scoring.
    """
