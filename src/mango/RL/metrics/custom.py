"""
Custom metrics for molecular generation.

These metrics implement domain-specific scoring functions not available
in standard cheminformatics libraries.
"""

import math
from typing import Any

import numpy as np
from rdkit import Chem

from .base import BatchMetric, Metric, parallel_score, resolve_n_jobs
from .registry import MetricRegistry


def _create_molscore(**kwargs: Any) -> Any:
    """
    Create MolScore instance lazily to avoid import-time side effects.

    Returns:
        Instantiated molscore.MolScore object
    """
    from molscore import MolScore

    return MolScore(**kwargs)


class ComplexityMetric(Metric):
    """
    Molecular complexity based on heavy atom count.

    Rewards molecules with reasonable complexity (not too simple, not too complex).
    This discourages trivial structures like benzene while penalizing very large molecules.

    Score ranges from 0 (too simple or too complex) to 1 (optimal complexity).
    """

    def __init__(
        self,
        min_atoms: int = 10,
        max_atoms: int = 50,
        invalid_value: float = 0.0,
    ):
        """
        Initialize complexity metric.

        Args:
            min_atoms: Minimum heavy atoms for full bonus (default: 10)
            max_atoms: Maximum heavy atoms before penalty (default: 50)
            invalid_value: Score to assign to invalid molecules
        """
        self.min_atoms = min_atoms
        self.max_atoms = max_atoms
        self.invalid_value = invalid_value

    def compute(self, smiles_list: list[str | None]) -> np.ndarray:
        """
        Compute complexity scores for a batch of molecules.

        Args:
            smiles_list: List of SMILES strings (may contain None)

        Returns:
            Array of complexity scores in [0, 1]
        """
        scores = np.zeros(len(smiles_list))

        for i, smiles in enumerate(smiles_list):
            if smiles is None:
                scores[i] = self.invalid_value
                continue

            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                scores[i] = self.invalid_value
            else:
                try:
                    n_atoms = mol.GetNumHeavyAtoms()

                    if n_atoms < self.min_atoms:
                        # Linear ramp from 0 at 0 atoms to 1 at min_atoms
                        scores[i] = n_atoms / self.min_atoms
                    elif n_atoms <= self.max_atoms:
                        scores[i] = 1.0
                    else:
                        # Gentle decrease for very large molecules
                        excess = n_atoms - self.max_atoms
                        scores[i] = max(0.0, 1.0 - excess / 50)
                except Exception:
                    scores[i] = self.invalid_value

        return scores

    @property
    def name(self) -> str:
        return "complexity"

    def __repr__(self) -> str:
        return (
            f"ComplexityMetric(min_atoms={self.min_atoms}, max_atoms={self.max_atoms})"
        )


class UniquenessMetric(BatchMetric):
    """
    Batch-level uniqueness penalty for duplicate molecules.

    Penalizes molecules that appear multiple times in the same batch.
    This encourages diversity during generation.

    Uses logarithmic penalty to avoid extreme negative values for
    highly duplicated molecules.

    Score ranges from 0 (many duplicates) to 1 (unique in batch).
    """

    def __init__(self, invalid_value: float = 0.0):
        """
        Initialize uniqueness metric.

        Args:
            invalid_value: Score to assign to invalid molecules
        """
        self.invalid_value = invalid_value

    def compute(self, smiles_list: list[str | None]) -> np.ndarray:
        """
        Compute uniqueness penalties for a batch of molecules.

        Args:
            smiles_list: List of SMILES strings (may contain None)

        Returns:
            Array of uniqueness scores in [0, 1]
        """
        scores = np.zeros(len(smiles_list))

        # Convert to canonical SMILES for comparison
        canonical_smiles = []
        for smiles in smiles_list:
            if smiles is None:
                canonical_smiles.append(None)
            else:
                mol = Chem.MolFromSmiles(smiles)
                if mol is not None:
                    try:
                        canonical_smiles.append(Chem.MolToSmiles(mol, canonical=True))
                    except Exception:
                        canonical_smiles.append(None)
                else:
                    canonical_smiles.append(None)

        # Count occurrences of each canonical SMILES
        smiles_counts = {}
        for smi in canonical_smiles:
            if smi is not None:
                smiles_counts[smi] = smiles_counts.get(smi, 0) + 1

        # Assign penalties based on counts
        for i, smi in enumerate(canonical_smiles):
            if smi is None:
                scores[i] = self.invalid_value
            else:
                count = smiles_counts[smi]
                # Logarithmic penalty: unique=1.0, 2 copies=0.69, 10 copies=0.0
                # Clamped to [0, 1] to avoid extreme values
                scores[i] = max(0.0, 1.0 - math.log(count + 1) / math.log(10))

        return scores

    @property
    def name(self) -> str:
        return "uniqueness"


class ValidityMetric(Metric):
    """
    Binary validity score based on RDKit sanitization.

    Returns 1.0 for valid molecules (can be parsed and sanitized by RDKit)
    and 0.0 for invalid molecules.

    Useful for explicitly rewarding valid chemistry when combined with
    other metrics.
    """

    def __init__(self, valid_value: float = 1.0, invalid_value: float = 0.0):
        """
        Initialize validity metric.

        Args:
            valid_value: Score for valid molecules (default: 1.0)
            invalid_value: Score for invalid molecules (default: 0.0)
        """
        self.valid_value = valid_value
        self.invalid_value = invalid_value

    def compute(self, smiles_list: list[str | None]) -> np.ndarray:
        """
        Compute validity scores for a batch of molecules.

        Args:
            smiles_list: List of SMILES strings (may contain None)

        Returns:
            Array of validity scores (0 or 1)
        """
        scores = np.zeros(len(smiles_list))

        for i, smiles in enumerate(smiles_list):
            if smiles is None:
                scores[i] = self.invalid_value
                continue

            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                scores[i] = self.invalid_value
            else:
                # Additional sanitization check
                try:
                    Chem.SanitizeMol(mol)
                    scores[i] = self.valid_value
                except Exception:
                    scores[i] = self.invalid_value

        return scores

    @property
    def name(self) -> str:
        return "validity"


class SAScoreMetric(Metric):
    """
    Synthetic Accessibility Score.

    Estimates how easy a molecule would be to synthesize.
    Lower scores indicate easier synthesis.

    Note: Requires the sascorer module from RDKit Contrib.
    Falls back to constant score if not available.
    """

    def __init__(self, invalid_value: float = 10.0, n_jobs: int = -1):
        """
        Initialize SAScore metric.

        Args:
            invalid_value: Score to assign to invalid molecules (high = hard to synthesize)
            n_jobs: Parallel threads (-1 = all cores, 1 = sequential)
        """
        self.invalid_value = invalid_value
        self.n_jobs = resolve_n_jobs(n_jobs)
        self.sascorer_available = False

        try:
            import os
            import sys

            from rdkit.Chem import RDConfig

            sys.path.append(os.path.join(RDConfig.RDContribDir, "SA_Score"))
            import sascorer

            self.sascorer = sascorer
            self.sascorer_available = True
        except Exception:
            import warnings

            warnings.warn(
                "SAScore not available. Install RDKit Contrib or metric will return 5.0 for all molecules.",
                stacklevel=2,
            )

    def _score_single(self, smiles: str | None) -> float:
        """Compute SA score for one molecule (thread-safe)."""
        if smiles is None:
            return self.invalid_value

        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return self.invalid_value

        try:
            raw_score = self.sascorer.calculateScore(mol)
            if raw_score is None or not np.isfinite(raw_score):
                return self.invalid_value
            return float(raw_score)
        except Exception:
            return self.invalid_value

    def compute(self, smiles_list: list[str | None]) -> np.ndarray:
        """Compute SA scores for a batch of molecules."""
        if not self.sascorer_available:
            scores = np.empty(len(smiles_list), dtype=np.float32)
            scores[:] = 5.0
            return scores
        return parallel_score(smiles_list, self._score_single, self.n_jobs)

    @property
    def name(self) -> str:
        return "sa_score"


class SmartsMetric(Metric):
    """
    Binary score that matches the SMARTS pattern with molecule.

    Returns 1.0 for match and 0.0 for mismatch.
    """

    def __init__(
        self,
        pattern: str,
        contains: bool,
        match_value: float = 1.0,
        mismatch_value: float = 0.0,
        invalid_value: float = 0.0,
    ):
        """
        Initialize validity metric.

        Args:
            pattern: SMARTS pattern
            contains: if True -- match returns positive reward. Esle -- negative.
            valid_value: Score for valid molecules (default: 1.0)
            invalid_value: Score for invalid molecules (default: 0.0)
        """
        self.match_value = match_value
        self.mismatch_value = mismatch_value
        self.invalid_value = invalid_value

    def compute(self, smiles_list: list[str | None]) -> np.ndarray:
        """
        Compute validity scores for a batch of molecules.

        Args:
            smiles_list: List of SMILES strings (may contain None)

        Returns:
            Array of validity scores (0 or 1)
        """
        scores = np.zeros(len(smiles_list))

        for i, smiles in enumerate(smiles_list):
            if smiles is None:
                scores[i] = self.invalid_value
                continue

            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                scores[i] = self.invalid_value
            else:
                # Additional sanitization check
                try:
                    Chem.SanitizeMol(mol)
                    scores[i] = self.valid_value
                except Exception:
                    scores[i] = self.invalid_value

        return scores

    @property
    def name(self) -> str:
        return "validity"


class MolScoreMetric(Metric):
    """
    MolScore objective wrapper for RL reward integration.

    This metric delegates scoring to `molscore.MolScore` using either a custom
    JSON task config or a preset in "Category:Task" format.
    """

    def __init__(
        self,
        task_config: str,
        model_name: str = "mango",
        output_dir: str | None = None,
        add_run_dir: bool = True,
        run_name: str | None = None,
        budget: int | None = None,
        termination_threshold: int | None = None,
        termination_patience: int | None = None,
        termination_exit: bool = False,
        score_invalids: bool = False,
        replay_size: int | None = None,
        replay_purge: bool = True,
        invalid_value: float = 0.0,
        validate_smiles: bool = True,
        use_score_only: bool = True,
    ):
        """
        Initialize MolScore metric.

        Args:
            task_config: Path to MolScore JSON config or preset "Category:Task"
            model_name: Model name used by MolScore logs/artifacts
            output_dir: Optional MolScore output directory
            add_run_dir: Whether MolScore creates nested run directory
            run_name: Optional MolScore run name override
            budget: Optional MolScore termination budget
            termination_threshold: Optional MolScore early-stop threshold
            termination_patience: Optional MolScore early-stop patience
            termination_exit: Whether MolScore should terminate on criterion
            score_invalids: Whether MolScore should score invalid molecules
            replay_size: Optional MolScore replay buffer size
            replay_purge: MolScore replay purge behavior
            invalid_value: Score assigned to invalid/failed entries
            validate_smiles: If True, RDKit-validate before sending to MolScore
            use_score_only: If True, use MolScore score-only mode
        """
        self.invalid_value = invalid_value
        self.validate_smiles = validate_smiles
        self.use_score_only = use_score_only
        self._scorer = _create_molscore(
            model_name=model_name,
            task_config=task_config,
            output_dir=output_dir,
            add_run_dir=add_run_dir,
            run_name=run_name,
            budget=budget,
            termination_threshold=termination_threshold,
            termination_patience=termination_patience,
            termination_exit=termination_exit,
            score_invalids=score_invalids,
            replay_size=replay_size,
            replay_purge=replay_purge,
        )

    def compute(self, smiles_list: list[str | None]) -> np.ndarray:
        """
        Compute MolScore objective for a batch of molecules.

        Args:
            smiles_list: List of SMILES strings (may contain None)

        Returns:
            Array of MolScore values
        """
        scores = np.full(len(smiles_list), self.invalid_value, dtype=np.float32)
        if not smiles_list:
            return scores

        valid_entries: list[tuple[int, str]] = []
        for i, smiles in enumerate(smiles_list):
            if smiles is None:
                continue
            if self.validate_smiles and Chem.MolFromSmiles(smiles) is None:
                continue
            valid_entries.append((i, smiles))

        if not valid_entries:
            return scores
        valid_indices, valid_smiles = zip(*valid_entries, strict=True)

        try:
            if self.use_score_only:
                molscore_values = self._scorer.score_only(valid_smiles, flt=True)
            else:
                molscore_values = self._scorer(valid_smiles, flt=True, score_only=False)
        except Exception as e:
            raise RuntimeError(f"MolScore scoring failed: {e}") from e

        if len(molscore_values) != len(valid_smiles):
            raise RuntimeError(
                "MolScore returned a different number of scores than input molecules"
            )

        for i, value in zip(valid_indices, molscore_values, strict=True):
            try:
                parsed_value = float(value)
            except (TypeError, ValueError):
                continue

            if np.isfinite(parsed_value):
                scores[i] = parsed_value

        return scores

    @property
    def name(self) -> str:
        return "molscore"


# Auto-register custom metrics
MetricRegistry.register("complexity", ComplexityMetric)
MetricRegistry.register("uniqueness", UniquenessMetric)
MetricRegistry.register("validity", ValidityMetric)
MetricRegistry.register("sa_score", SAScoreMetric)
MetricRegistry.register("molscore", MolScoreMetric)
