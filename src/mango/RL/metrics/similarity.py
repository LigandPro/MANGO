"""
Similarity-based metrics for comparing molecules.

These metrics compute molecular similarity using fingerprints.
Useful for biasing generation towards or away from reference molecules.
"""

import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator, rdFMCS
from rdkit.Chem.Scaffolds import MurckoScaffold

from .base import Metric, parallel_score, resolve_n_jobs
from .registry import MetricRegistry


class TanimotoSimilarityMetric(Metric):
    """
    Tanimoto similarity to a target molecule using Morgan fingerprints.

    Computes the Tanimoto coefficient between generated molecules and
    a specified target molecule. Values range from 0 (no similarity) to
    1 (identical).

    Commonly used for scaffold hopping or lead optimization tasks.
    """

    def __init__(
        self,
        target_smiles: str,
        radius: int = 2,
        nBits: int = 2048,
        invalid_value: float = 0.0,
    ):
        """
        Initialize Tanimoto similarity metric.

        Args:
            target_smiles: SMILES string of the reference molecule
            radius: Morgan fingerprint radius (default: 2, equivalent to ECFP4)
            nBits: Fingerprint size in bits (default: 2048)
            invalid_value: Score to assign to invalid molecules

        Raises:
            ValueError: If target_smiles is invalid
        """
        self.target_smiles = target_smiles
        self.radius = radius
        self.nBits = nBits
        self.invalid_value = invalid_value

        # Pre-compute target fingerprint
        target_mol = Chem.MolFromSmiles(target_smiles)
        if target_mol is None:
            raise ValueError(f"Invalid target SMILES: {target_smiles}")

        self.fp_gen = rdFingerprintGenerator.GetMorganGenerator(
            radius=radius, fpSize=nBits
        )
        self.target_fp = self.fp_gen.GetFingerprint(target_mol)

    def compute(self, smiles_list: list[str | None]) -> np.ndarray:
        """
        Compute Tanimoto similarity to target for a batch of molecules.

        Args:
            smiles_list: List of SMILES strings (may contain None)

        Returns:
            Array of similarity scores in [0, 1]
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
                    fp = self.fp_gen.GetFingerprint(mol)
                    scores[i] = DataStructs.TanimotoSimilarity(self.target_fp, fp)
                except Exception:
                    scores[i] = self.invalid_value

        return scores

    @property
    def name(self) -> str:
        return "tanimoto_similarity"

    def __repr__(self) -> str:
        return (
            f"TanimotoSimilarityMetric(target='{self.target_smiles[:20]}...', "
            f"radius={self.radius}, nBits={self.nBits})"
        )


class MaxTanimotoSimilarityMetric(Metric):
    """
    Maximum Tanimoto similarity to a set of target molecules.

    For each generated molecule, computes similarity to all targets
    and returns the maximum. Useful when you have multiple reference
    structures and want to reward similarity to any of them.
    """

    def __init__(
        self,
        target_smiles_list: list[str],
        radius: int = 2,
        nBits: int = 2048,
        invalid_value: float = 0.0,
    ):
        """
        Initialize MaxTanimoto similarity metric.

        Args:
            target_smiles_list: List of reference SMILES strings
            radius: Morgan fingerprint radius (default: 2)
            nBits: Fingerprint size in bits (default: 2048)
            invalid_value: Score to assign to invalid molecules

        Raises:
            ValueError: If any target_smiles is invalid or list is empty
        """
        if not target_smiles_list:
            raise ValueError("target_smiles_list cannot be empty")

        self.target_smiles_list = target_smiles_list
        self.radius = radius
        self.nBits = nBits
        self.invalid_value = invalid_value

        # Pre-compute target fingerprints
        self.fp_gen = rdFingerprintGenerator.GetMorganGenerator(
            radius=radius, fpSize=nBits
        )
        self.target_fps = []

        for smiles in target_smiles_list:
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                raise ValueError(f"Invalid target SMILES: {smiles}")
            self.target_fps.append(self.fp_gen.GetFingerprint(mol))

    def compute(self, smiles_list: list[str | None]) -> np.ndarray:
        """
        Compute maximum Tanimoto similarity to targets for a batch.

        Args:
            smiles_list: List of SMILES strings (may contain None)

        Returns:
            Array of maximum similarity scores in [0, 1]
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
                    fp = self.fp_gen.GetFingerprint(mol)
                    # Compute similarity to all targets and take max
                    similarities = [
                        DataStructs.TanimotoSimilarity(target_fp, fp)
                        for target_fp in self.target_fps
                    ]
                    scores[i] = max(similarities)
                except Exception:
                    scores[i] = self.invalid_value

        return scores

    @property
    def name(self) -> str:
        return "max_tanimoto_similarity"

    def __repr__(self) -> str:
        return (
            f"MaxTanimotoSimilarityMetric(n_targets={len(self.target_smiles_list)}, "
            f"radius={self.radius}, nBits={self.nBits})"
        )


class DissimilarityMetric(Metric):
    """
    Dissimilarity to a target molecule (1 - Tanimoto similarity).

    Useful for avoiding certain chemical structures or scaffolds.
    Values range from 0 (identical) to 1 (completely dissimilar).
    """

    def __init__(
        self,
        target_smiles: str,
        radius: int = 2,
        nBits: int = 2048,
        invalid_value: float = 0.0,
    ):
        """
        Initialize dissimilarity metric.

        Args:
            target_smiles: SMILES string to avoid
            radius: Morgan fingerprint radius (default: 2)
            nBits: Fingerprint size in bits (default: 2048)
            invalid_value: Score to assign to invalid molecules
        """
        # Reuse TanimotoSimilarityMetric internally
        self.similarity_metric = TanimotoSimilarityMetric(
            target_smiles=target_smiles,
            radius=radius,
            nBits=nBits,
            invalid_value=invalid_value,
        )

    def compute(self, smiles_list: list[str | None]) -> np.ndarray:
        """
        Compute dissimilarity (1 - similarity) for a batch.

        Args:
            smiles_list: List of SMILES strings (may contain None)

        Returns:
            Array of dissimilarity scores in [0, 1]
        """
        similarities = self.similarity_metric.compute(smiles_list)
        # Invert: high dissimilarity = low similarity
        # Keep invalid_value as-is (likely 0.0, which becomes 1.0 dissimilarity)
        return 1.0 - similarities

    @property
    def name(self) -> str:
        return "dissimilarity"

    def __repr__(self) -> str:
        return f"DissimilarityMetric(target='{self.similarity_metric.target_smiles[:20]}...')"


class ScaffoldSimilarityMetric(Metric):
    """
    Tanimoto similarity between Murcko scaffolds.

    Rewards molecules that preserve the core scaffold of a reference molecule,
    while allowing decoration changes around that scaffold.
    """

    def __init__(
        self,
        target_smiles: str,
        radius: int = 2,
        nBits: int = 2048,
        invalid_value: float = 0.0,
        n_jobs: int = -1,
    ):
        """
        Initialize scaffold similarity metric.

        Args:
            target_smiles: SMILES string of the reference molecule
            radius: Morgan fingerprint radius
            nBits: Fingerprint size in bits
            invalid_value: Score to assign to invalid molecules
            n_jobs: Parallel threads (-1 = all cores, 1 = sequential)

        Raises:
            ValueError: If target SMILES or target scaffold cannot be constructed
        """
        self.target_smiles = target_smiles
        self.radius = radius
        self.nBits = nBits
        self.invalid_value = invalid_value
        self.n_jobs = resolve_n_jobs(n_jobs)

        target_mol = Chem.MolFromSmiles(target_smiles)
        if target_mol is None:
            raise ValueError(f"Invalid target SMILES: {target_smiles}")

        target_scaffold = MurckoScaffold.GetScaffoldForMol(target_mol)
        if target_scaffold is None or target_scaffold.GetNumAtoms() == 0:
            raise ValueError(
                f"Failed to extract Murcko scaffold from target SMILES: {target_smiles}"
            )

        self.fp_gen = rdFingerprintGenerator.GetMorganGenerator(
            radius=radius, fpSize=nBits
        )
        self.target_scaffold_fp = self.fp_gen.GetFingerprint(target_scaffold)

    def _score_single(self, smiles: str | None) -> float:
        """Compute scaffold similarity for one molecule (thread-safe)."""
        if smiles is None:
            return self.invalid_value

        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return self.invalid_value

        try:
            scaffold = MurckoScaffold.GetScaffoldForMol(mol)
            if scaffold is None or scaffold.GetNumAtoms() == 0:
                return self.invalid_value

            scaffold_fp = self.fp_gen.GetFingerprint(scaffold)
            return float(
                DataStructs.TanimotoSimilarity(self.target_scaffold_fp, scaffold_fp)
            )
        except Exception:
            return self.invalid_value

    def compute(self, smiles_list: list[str | None]) -> np.ndarray:
        """Compute scaffold similarity to target scaffold for a batch."""
        return parallel_score(smiles_list, self._score_single, self.n_jobs)

    @property
    def name(self) -> str:
        return "scaffold_similarity"


class ScaffoldDecorationGapLegacyMetric(Metric):
    """
    Decoration change score under scaffold constraint.

    Computes max(0, scaffold_similarity - molecule_similarity), which is high
    when a molecule keeps the same scaffold but differs at the full-structure level.
    """

    def __init__(
        self,
        target_smiles: str,
        radius: int = 2,
        nBits: int = 2048,
        invalid_value: float = 0.0,
        clip_to_unit_interval: bool = True,
        n_jobs: int = -1,
    ):
        """
        Initialize scaffold decoration gap metric.

        Args:
            target_smiles: SMILES string of the reference molecule
            radius: Morgan fingerprint radius
            nBits: Fingerprint size in bits
            invalid_value: Score to assign to invalid molecules
            clip_to_unit_interval: Clip score to [0, 1]
            n_jobs: Parallel threads (-1 = all cores, 1 = sequential)
        """
        self.target_smiles = target_smiles
        self.radius = radius
        self.nBits = nBits
        self.invalid_value = invalid_value
        self.clip_to_unit_interval = clip_to_unit_interval
        self.n_jobs = resolve_n_jobs(n_jobs)

        target_mol = Chem.MolFromSmiles(target_smiles)
        if target_mol is None:
            raise ValueError(f"Invalid target SMILES: {target_smiles}")

        target_scaffold = MurckoScaffold.GetScaffoldForMol(target_mol)
        if target_scaffold is None or target_scaffold.GetNumAtoms() == 0:
            raise ValueError(
                f"Failed to extract Murcko scaffold from target SMILES: {target_smiles}"
            )

        self.fp_gen = rdFingerprintGenerator.GetMorganGenerator(
            radius=radius, fpSize=nBits
        )
        self.target_mol_fp = self.fp_gen.GetFingerprint(target_mol)
        self.target_scaffold_fp = self.fp_gen.GetFingerprint(target_scaffold)

    def _score_single(self, smiles: str | None) -> float:
        """Compute decoration gap for one molecule (thread-safe)."""
        if smiles is None:
            return self.invalid_value

        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return self.invalid_value

        try:
            scaffold = MurckoScaffold.GetScaffoldForMol(mol)
            if scaffold is None or scaffold.GetNumAtoms() == 0:
                return self.invalid_value

            mol_fp = self.fp_gen.GetFingerprint(mol)
            scaffold_fp = self.fp_gen.GetFingerprint(scaffold)

            scaffold_similarity = DataStructs.TanimotoSimilarity(
                self.target_scaffold_fp, scaffold_fp
            )
            molecule_similarity = DataStructs.TanimotoSimilarity(
                self.target_mol_fp, mol_fp
            )
            gap = max(0.0, scaffold_similarity - molecule_similarity)
            if self.clip_to_unit_interval:
                return float(np.clip(gap, 0.0, 1.0))
            return float(gap)
        except Exception:
            return self.invalid_value

    def compute(self, smiles_list: list[str | None]) -> np.ndarray:
        """Compute decoration gap scores for a batch of molecules."""
        return parallel_score(smiles_list, self._score_single, self.n_jobs)

    @property
    def name(self) -> str:
        return "scaffold_decoration_gap_legacy"


def _murcko_scaffold_similarity(
    fp_gen,
    target_scaffold_fp,
    mol: Chem.Mol,
) -> float | None:
    """Tanimoto similarity between Murcko scaffolds (candidate vs reference).

    Returns:
        Similarity in [0, 1], or None if the candidate scaffold cannot be scored.
    """
    try:
        scaffold = MurckoScaffold.GetScaffoldForMol(mol)
        if scaffold is None or scaffold.GetNumAtoms() == 0:
            return None
        scaffold_fp = fp_gen.GetFingerprint(scaffold)
        return float(DataStructs.TanimotoSimilarity(target_scaffold_fp, scaffold_fp))
    except Exception:
        return None


def _logistic_sigmoid(x: float) -> float:
    """Numerically stable logistic sigmoid for scalar x."""
    if x >= 0:
        z = np.exp(-np.clip(x, -50.0, 50.0))
        return float(1.0 / (1.0 + z))
    z = np.exp(np.clip(x, -50.0, 50.0))
    return float(z / (1.0 + z))


def _murcko_substituent_similarity(
    fp_gen,
    target_mol: Chem.Mol,
    target_substituent_atoms: tuple[int, ...],
    scaffold_match_query: Chem.Mol,
    mol: Chem.Mol,
) -> float:
    """Tanimoto between substituent-only Morgan fingerprints; 0.0 if not defined."""
    if not target_substituent_atoms:
        return 0.0

    mol_match = mol.GetSubstructMatch(scaffold_match_query)
    if not mol_match:
        return 0.0

    mol_subs = tuple(i for i in range(mol.GetNumAtoms()) if i not in mol_match)
    if not mol_subs:
        return 0.0

    try:
        fp_t = fp_gen.GetFingerprint(target_mol, fromAtoms=target_substituent_atoms)
        fp_m = fp_gen.GetFingerprint(mol, fromAtoms=mol_subs)
        return float(DataStructs.TanimotoSimilarity(fp_t, fp_m))
    except Exception:
        return 0.0


def _candidate_substituent_atoms(
    scaffold_match_query: Chem.Mol,
    mol: Chem.Mol,
) -> tuple[int, ...]:
    """Atoms outside the first scaffold substructure match."""
    mol_match = mol.GetSubstructMatch(scaffold_match_query)
    if not mol_match:
        return ()
    return tuple(i for i in range(mol.GetNumAtoms()) if i not in mol_match)


def _resolve_decoration_presence_saturation_atoms(
    target_scaffold: Chem.Mol,
    decoration_presence_saturation_atoms: int | None,
) -> int:
    """Resolve the scaffold-only-target decoration presence saturation point."""
    if decoration_presence_saturation_atoms is None:
        return max(4, int(np.ceil(target_scaffold.GetNumAtoms() / 3.0)))
    if decoration_presence_saturation_atoms <= 0:
        raise ValueError(
            "decoration_presence_saturation_atoms must be positive, "
            f"got {decoration_presence_saturation_atoms}"
        )
    return decoration_presence_saturation_atoms


def _validate_decoration_novelty_weight(decoration_novelty_weight: float) -> None:
    """Validate scaffold-only-target decoration novelty mixing weight."""
    if not 0.0 <= decoration_novelty_weight <= 1.0:
        raise ValueError(
            "decoration_novelty_weight must be in [0, 1], "
            f"got {decoration_novelty_weight}"
        )


def _scaffold_only_decoration_term(
    scaffold_match_query: Chem.Mol,
    mol: Chem.Mol,
    full_molecule_tanimoto: float,
    saturation_atoms: int,
    novelty_weight: float,
) -> float:
    """Bounded decoration presence plus mild novelty for scaffold-only targets."""
    candidate_substituent_atoms = _candidate_substituent_atoms(
        scaffold_match_query,
        mol,
    )
    if not candidate_substituent_atoms:
        return 0.0

    presence = min(len(candidate_substituent_atoms) / saturation_atoms, 1.0)
    novelty = 1.0 - full_molecule_tanimoto
    return float(presence * ((1.0 - novelty_weight) + novelty_weight * novelty))


class AdaptiveScaffoldSubstituentMetric(Metric):
    """
    Adaptive reward: Murcko scaffold similarity alone until the scaffold is present
    as a substructure, then combine scaffold similarity with a substituent
    (decoration) similarity penalty.

    Substituent similarity uses Morgan fingerprints restricted to atoms that are
    not part of the Murcko scaffold match. If either side has no substituent
    atoms, substituent similarity is defined as 0.0 (no penalty from that term).
    """

    def __init__(
        self,
        target_smiles: str,
        w1: float = 1.0,
        w2: float = 1.0,
        alpha: float = 1.0,
        radius: int = 2,
        nBits: int = 2048,
        invalid_value: float = 0.0,
        use_generic_scaffold_query: bool = False,
        formula: str = "linear",
        clip_combined: bool = True,
        n_jobs: int = -1,
    ):
        """
        Initialize adaptive scaffold / substituent metric.

        Args:
            target_smiles: SMILES string of the reference molecule
            w1: Weight on scaffold similarity in the match branch
            w2: Weight on substituent similarity in linear / clipped_linear formulas
            alpha: Strength for multiplicative formula ``S * (1 - alpha * R)``
            radius: Morgan fingerprint radius
            nBits: Fingerprint size in bits
            invalid_value: Score for invalid SMILES
            use_generic_scaffold_query: If True, use a genericized Murcko query for
                ``HasSubstructMatch`` only; scaffold similarity still uses Murcko
                scaffolds
            formula: ``linear`` (``w1*S - w2*R``), ``clipped_linear`` (non-negative
                linear part), or ``multiplicative``
            clip_combined: Clip outputs to [0, 1]
            n_jobs: Parallel threads for batch scoring

        Raises:
            ValueError: If target SMILES or Murcko scaffold is invalid, or formula
                is unknown
        """
        if formula not in ("linear", "clipped_linear", "multiplicative"):
            raise ValueError(
                f"formula must be 'linear', 'clipped_linear', or 'multiplicative', "
                f"got {formula!r}"
            )
        self.target_smiles = target_smiles
        self.w1 = w1
        self.w2 = w2
        self.alpha = alpha
        self.radius = radius
        self.nBits = nBits
        self.invalid_value = invalid_value
        self.use_generic_scaffold_query = use_generic_scaffold_query
        self.formula = formula
        self.clip_combined = clip_combined
        self.n_jobs = resolve_n_jobs(n_jobs)

        target_mol = Chem.MolFromSmiles(target_smiles)
        if target_mol is None:
            raise ValueError(f"Invalid target SMILES: {target_smiles}")

        target_scaffold = MurckoScaffold.GetScaffoldForMol(target_mol)
        if target_scaffold is None or target_scaffold.GetNumAtoms() == 0:
            raise ValueError(
                f"Failed to extract Murcko scaffold from target SMILES: {target_smiles}"
            )

        self.target_mol = target_mol
        self.target_scaffold = target_scaffold
        self.fp_gen = rdFingerprintGenerator.GetMorganGenerator(
            radius=radius, fpSize=nBits
        )
        self.target_scaffold_fp = self.fp_gen.GetFingerprint(target_scaffold)

        target_match = self.target_mol.GetSubstructMatch(self.target_scaffold)
        self._target_substituent_atoms = tuple(
            i for i in range(self.target_mol.GetNumAtoms()) if i not in target_match
        )

        if use_generic_scaffold_query:
            query_params = Chem.AdjustQueryParameters()
            query_params.makeAtomsGeneric = True
            self._scaffold_match_query = Chem.AdjustQueryProperties(
                target_scaffold, query_params
            )
        else:
            self._scaffold_match_query = target_scaffold

    def _substituent_similarity(self, mol: Chem.Mol) -> float:
        """Tanimoto between substituent-only fingerprints; 0.0 if no substituents."""
        return _murcko_substituent_similarity(
            self.fp_gen,
            self.target_mol,
            self._target_substituent_atoms,
            self._scaffold_match_query,
            mol,
        )

    def _combine(self, scaffold_sim: float, substituent_sim: float) -> float:
        """Combine S and R for the match branch."""
        if self.formula == "linear":
            raw = self.w1 * scaffold_sim - self.w2 * substituent_sim
        elif self.formula == "clipped_linear":
            raw = max(0.0, self.w1 * scaffold_sim - self.w2 * substituent_sim)
        else:
            raw = scaffold_sim * (1.0 - self.alpha * substituent_sim)

        if self.clip_combined:
            return float(np.clip(raw, 0.0, 1.0))
        return float(raw)

    def _score_single(self, smiles: str | None) -> float:
        """Compute adaptive score for one molecule (thread-safe)."""
        if smiles is None:
            return self.invalid_value

        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return self.invalid_value

        try:
            s = _murcko_scaffold_similarity(
                self.fp_gen,
                self.target_scaffold_fp,
                mol,
            )
            if s is None:
                return self.invalid_value

            if not mol.HasSubstructMatch(self._scaffold_match_query):
                out = s
                if self.clip_combined:
                    out = float(np.clip(out, 0.0, 1.0))
                return out

            r = self._substituent_similarity(mol)
            return self._combine(s, r)
        except Exception:
            return self.invalid_value

    def compute(self, smiles_list: list[str | None]) -> np.ndarray:
        """Compute adaptive scores for a batch of molecules."""
        return parallel_score(smiles_list, self._score_single, self.n_jobs)

    @property
    def name(self) -> str:
        return "adaptive_scaffold_substituent"


class StagedAdaptiveSimilarityMetric(Metric):
    """
    Stateless smooth blend of full-molecule Tanimoto, Murcko scaffold similarity,
    and substituent dissimilarity.

    Two logistic gates on Murcko scaffold similarity ``S`` control how much each
    regime contributes: low ``S`` emphasizes global Tanimoto; mid ``S`` mixes
    Tanimoto and scaffold; high ``S`` adds substituent dissimilarity
    (1 - substituent Tanimoto) scaled by substructure match indicator.
    """

    def __init__(
        self,
        target_smiles: str,
        tau_low: float = 0.3,
        tau_high: float = 0.7,
        gate_scale: float = 0.05,
        w_stage2_tanimoto: float = 0.5,
        w_stage2_scaffold: float = 0.5,
        w_stage3_tanimoto: float = 0.1,
        w_stage3_scaffold: float = 0.45,
        w_stage3_sub_dissim: float = 0.45,
        radius: int = 2,
        nBits: int = 2048,
        invalid_value: float = 0.0,
        use_generic_scaffold_query: bool = False,
        clip_output: bool = True,
        n_jobs: int = -1,
    ):
        """
        Initialize stateless staged similarity metric.

        Args:
            target_smiles: Reference molecule SMILES
            tau_low: Center of first gate (ramps toward T/S mix)
            tau_high: Center of second gate (ramps toward third recipe)
            gate_scale: Positive scale for both sigmoids (smaller = sharper gates)
            w_stage2_tanimoto: Weight on Tanimoto in mid regime blend
            w_stage2_scaffold: Weight on scaffold similarity in mid regime blend
            w_stage3_tanimoto: Weight on Tanimoto in high-S regime
            w_stage3_scaffold: Weight on scaffold similarity in high-S regime
            w_stage3_sub_dissim: Weight on substituent dissimilarity (times I)
            radius: Morgan fingerprint radius
            nBits: Fingerprint size in bits
            invalid_value: Score for invalid SMILES
            use_generic_scaffold_query: Generic Murcko query for ``HasSubstructMatch``
            clip_output: Clip final score to [0, 1]
            n_jobs: Parallel threads for batch scoring

        Raises:
            ValueError: If target is invalid or gate_scale <= 0
        """
        if gate_scale <= 0:
            raise ValueError(f"gate_scale must be positive, got {gate_scale}")
        self.target_smiles = target_smiles
        self.tau_low = tau_low
        self.tau_high = tau_high
        self.gate_scale = gate_scale
        self.w_stage2_tanimoto = w_stage2_tanimoto
        self.w_stage2_scaffold = w_stage2_scaffold
        self.w_stage3_tanimoto = w_stage3_tanimoto
        self.w_stage3_scaffold = w_stage3_scaffold
        self.w_stage3_sub_dissim = w_stage3_sub_dissim
        self.radius = radius
        self.nBits = nBits
        self.invalid_value = invalid_value
        self.use_generic_scaffold_query = use_generic_scaffold_query
        self.clip_output = clip_output
        self.n_jobs = resolve_n_jobs(n_jobs)

        target_mol = Chem.MolFromSmiles(target_smiles)
        if target_mol is None:
            raise ValueError(f"Invalid target SMILES: {target_smiles}")

        target_scaffold = MurckoScaffold.GetScaffoldForMol(target_mol)
        if target_scaffold is None or target_scaffold.GetNumAtoms() == 0:
            raise ValueError(
                f"Failed to extract Murcko scaffold from target SMILES: {target_smiles}"
            )

        self.target_mol = target_mol
        self.target_scaffold = target_scaffold
        self.fp_gen = rdFingerprintGenerator.GetMorganGenerator(
            radius=radius, fpSize=nBits
        )
        self.target_mol_fp = self.fp_gen.GetFingerprint(target_mol)
        self.target_scaffold_fp = self.fp_gen.GetFingerprint(target_scaffold)

        target_match = self.target_mol.GetSubstructMatch(self.target_scaffold)
        self._target_substituent_atoms = tuple(
            i for i in range(self.target_mol.GetNumAtoms()) if i not in target_match
        )

        if use_generic_scaffold_query:
            query_params = Chem.AdjustQueryParameters()
            query_params.makeAtomsGeneric = True
            self._scaffold_match_query = Chem.AdjustQueryProperties(
                target_scaffold, query_params
            )
        else:
            self._scaffold_match_query = target_scaffold

    def _score_single(self, smiles: str | None) -> float:
        """Compute staged score for one molecule (thread-safe)."""
        if smiles is None:
            return self.invalid_value

        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return self.invalid_value

        try:
            mol_fp = self.fp_gen.GetFingerprint(mol)
            t = float(DataStructs.TanimotoSimilarity(self.target_mol_fp, mol_fp))

            s = _murcko_scaffold_similarity(
                self.fp_gen,
                self.target_scaffold_fp,
                mol,
            )
            if s is None:
                return self.invalid_value

            u = _logistic_sigmoid((s - self.tau_low) / self.gate_scale)
            v = _logistic_sigmoid((s - self.tau_high) / self.gate_scale)

            match = 1.0 if mol.HasSubstructMatch(self._scaffold_match_query) else 0.0
            r_sub = _murcko_substituent_similarity(
                self.fp_gen,
                self.target_mol,
                self._target_substituent_atoms,
                self._scaffold_match_query,
                mol,
            )
            if not self._target_substituent_atoms:
                d_sub = 0.0
            else:
                d_sub = 1.0 - r_sub

            w2a, w2b = self.w_stage2_tanimoto, self.w_stage2_scaffold
            w3a, w3b, w3c = (
                self.w_stage3_tanimoto,
                self.w_stage3_scaffold,
                self.w_stage3_sub_dissim,
            )

            r = (1.0 - u) * t
            r += u * (1.0 - v) * (w2a * t + w2b * s)
            r += u * v * (w3a * t + w3b * s + w3c * d_sub * match)

            if self.clip_output:
                r = float(np.clip(r, 0.0, 1.0))
            return float(r)
        except Exception:
            return self.invalid_value

    def compute(self, smiles_list: list[str | None]) -> np.ndarray:
        """Compute staged scores for a batch of molecules."""
        return parallel_score(smiles_list, self._score_single, self.n_jobs)

    @property
    def name(self) -> str:
        return "staged_adaptive_similarity"


class StagedAdaptiveSimilarityFixedMetric(StagedAdaptiveSimilarityMetric):
    """
    Staged adaptive similarity with scaffold-only-target decoration fallback.

    For targets that have no atoms outside their Murcko scaffold, the stage-3
    substituent term becomes bounded decoration presence plus mild full-molecule
    novelty. Targets with real substituents keep the original staged behavior.
    """

    def __init__(
        self,
        target_smiles: str,
        tau_low: float = 0.3,
        tau_high: float = 0.7,
        gate_scale: float = 0.05,
        w_stage2_tanimoto: float = 0.5,
        w_stage2_scaffold: float = 0.5,
        w_stage3_tanimoto: float = 0.1,
        w_stage3_scaffold: float = 0.45,
        w_stage3_sub_dissim: float = 0.45,
        radius: int = 2,
        nBits: int = 2048,
        invalid_value: float = 0.0,
        use_generic_scaffold_query: bool = False,
        clip_output: bool = True,
        decoration_presence_saturation_atoms: int | None = None,
        decoration_novelty_weight: float = 0.25,
        n_jobs: int = -1,
    ):
        super().__init__(
            target_smiles=target_smiles,
            tau_low=tau_low,
            tau_high=tau_high,
            gate_scale=gate_scale,
            w_stage2_tanimoto=w_stage2_tanimoto,
            w_stage2_scaffold=w_stage2_scaffold,
            w_stage3_tanimoto=w_stage3_tanimoto,
            w_stage3_scaffold=w_stage3_scaffold,
            w_stage3_sub_dissim=w_stage3_sub_dissim,
            radius=radius,
            nBits=nBits,
            invalid_value=invalid_value,
            use_generic_scaffold_query=use_generic_scaffold_query,
            clip_output=clip_output,
            n_jobs=n_jobs,
        )
        _validate_decoration_novelty_weight(decoration_novelty_weight)
        self.decoration_presence_saturation_atoms = decoration_presence_saturation_atoms
        self._decoration_presence_saturation_atoms = (
            _resolve_decoration_presence_saturation_atoms(
                self.target_scaffold,
                decoration_presence_saturation_atoms,
            )
        )
        self.decoration_novelty_weight = decoration_novelty_weight

    def _score_single(self, smiles: str | None) -> float:
        """Compute fixed staged score for one molecule (thread-safe)."""
        if smiles is None:
            return self.invalid_value

        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return self.invalid_value

        try:
            mol_fp = self.fp_gen.GetFingerprint(mol)
            t = float(DataStructs.TanimotoSimilarity(self.target_mol_fp, mol_fp))

            s = _murcko_scaffold_similarity(
                self.fp_gen,
                self.target_scaffold_fp,
                mol,
            )
            if s is None:
                return self.invalid_value

            u = _logistic_sigmoid((s - self.tau_low) / self.gate_scale)
            v = _logistic_sigmoid((s - self.tau_high) / self.gate_scale)

            match = 1.0 if mol.HasSubstructMatch(self._scaffold_match_query) else 0.0
            r_sub = _murcko_substituent_similarity(
                self.fp_gen,
                self.target_mol,
                self._target_substituent_atoms,
                self._scaffold_match_query,
                mol,
            )
            if not self._target_substituent_atoms:
                d_sub = _scaffold_only_decoration_term(
                    self._scaffold_match_query,
                    mol,
                    t,
                    self._decoration_presence_saturation_atoms,
                    self.decoration_novelty_weight,
                )
            else:
                d_sub = 1.0 - r_sub

            w2a, w2b = self.w_stage2_tanimoto, self.w_stage2_scaffold
            w3a, w3b, w3c = (
                self.w_stage3_tanimoto,
                self.w_stage3_scaffold,
                self.w_stage3_sub_dissim,
            )

            r = (1.0 - u) * t
            r += u * (1.0 - v) * (w2a * t + w2b * s)
            r += u * v * (w3a * t + w3b * s + w3c * d_sub * match)

            if self.clip_output:
                r = float(np.clip(r, 0.0, 1.0))
            return float(r)
        except Exception:
            return self.invalid_value

    @property
    def name(self) -> str:
        return "staged_adaptive_similarity_fixed"


class ScaffoldDecorationGapMetric(Metric):
    """
    Stage-3 inner recipe from staged adaptive similarity.

    Computes ``w3a * t + w3b * s + w3c * d_sub * match`` where:
    - ``t`` is full-molecule Tanimoto to target
    - ``s`` is Murcko scaffold similarity to target scaffold
    - ``d_sub`` is substituent dissimilarity ``(1 - r_sub)``
    - ``match`` indicates whether the scaffold query matches as a substructure
    """

    def __init__(
        self,
        target_smiles: str,
        w_stage3_tanimoto: float = 0.1,
        w_stage3_scaffold: float = 0.45,
        w_stage3_sub_dissim: float = 0.45,
        radius: int = 2,
        nBits: int = 2048,
        invalid_value: float = 0.0,
        use_generic_scaffold_query: bool = False,
        clip_output: bool = True,
        n_jobs: int = -1,
    ):
        """
        Initialize stage-3 inner similarity metric.

        Args:
            target_smiles: Reference molecule SMILES
            w_stage3_tanimoto: Weight on full-molecule Tanimoto term
            w_stage3_scaffold: Weight on scaffold similarity term
            w_stage3_sub_dissim: Weight on substituent dissimilarity term
            radius: Morgan fingerprint radius
            nBits: Fingerprint size in bits
            invalid_value: Score for invalid SMILES
            use_generic_scaffold_query: Generic Murcko query for ``HasSubstructMatch``
            clip_output: Clip final score to [0, 1]
            n_jobs: Parallel threads for batch scoring
        """
        self.target_smiles = target_smiles
        self.w_stage3_tanimoto = w_stage3_tanimoto
        self.w_stage3_scaffold = w_stage3_scaffold
        self.w_stage3_sub_dissim = w_stage3_sub_dissim
        self.radius = radius
        self.nBits = nBits
        self.invalid_value = invalid_value
        self.use_generic_scaffold_query = use_generic_scaffold_query
        self.clip_output = clip_output
        self.n_jobs = resolve_n_jobs(n_jobs)

        target_mol = Chem.MolFromSmiles(target_smiles)
        if target_mol is None:
            raise ValueError(f"Invalid target SMILES: {target_smiles}")

        target_scaffold = MurckoScaffold.GetScaffoldForMol(target_mol)
        if target_scaffold is None or target_scaffold.GetNumAtoms() == 0:
            raise ValueError(
                f"Failed to extract Murcko scaffold from target SMILES: {target_smiles}"
            )

        self.target_mol = target_mol
        self.target_scaffold = target_scaffold
        self.fp_gen = rdFingerprintGenerator.GetMorganGenerator(
            radius=radius, fpSize=nBits
        )
        self.target_mol_fp = self.fp_gen.GetFingerprint(target_mol)
        self.target_scaffold_fp = self.fp_gen.GetFingerprint(target_scaffold)

        target_match = self.target_mol.GetSubstructMatch(self.target_scaffold)
        self._target_substituent_atoms = tuple(
            i for i in range(self.target_mol.GetNumAtoms()) if i not in target_match
        )

        if use_generic_scaffold_query:
            query_params = Chem.AdjustQueryParameters()
            query_params.makeAtomsGeneric = True
            self._scaffold_match_query = Chem.AdjustQueryProperties(
                target_scaffold, query_params
            )
        else:
            self._scaffold_match_query = target_scaffold

    def _score_single(self, smiles: str | None) -> float:
        """Compute stage-3 inner score for one molecule (thread-safe)."""
        if smiles is None:
            return self.invalid_value

        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return self.invalid_value

        try:
            mol_fp = self.fp_gen.GetFingerprint(mol)
            t = float(DataStructs.TanimotoSimilarity(self.target_mol_fp, mol_fp))

            s = _murcko_scaffold_similarity(
                self.fp_gen,
                self.target_scaffold_fp,
                mol,
            )
            if s is None:
                return self.invalid_value

            match = 1.0 if mol.HasSubstructMatch(self._scaffold_match_query) else 0.0
            r_sub = _murcko_substituent_similarity(
                self.fp_gen,
                self.target_mol,
                self._target_substituent_atoms,
                self._scaffold_match_query,
                mol,
            )
            if not self._target_substituent_atoms:
                d_sub = 0.0
            else:
                d_sub = 1.0 - r_sub

            r = (
                self.w_stage3_tanimoto * t
                + self.w_stage3_scaffold * s
                + self.w_stage3_sub_dissim * d_sub * match
            )
            if self.clip_output:
                r = float(np.clip(r, 0.0, 1.0))
            return float(r)
        except Exception:
            return self.invalid_value

    def compute(self, smiles_list: list[str | None]) -> np.ndarray:
        """Compute stage-3 inner scores for a batch of molecules."""
        return parallel_score(smiles_list, self._score_single, self.n_jobs)

    @property
    def name(self) -> str:
        return "scaffold_decoration_gap"


class Stage3ScaffoldDecorationMetaMetric(Metric):
    """
    Fixed-gate meta-objective for scaffold-preserving decoration search.

    Computes ``u * v * (w_scaffold * S + w_sub_dissim * D_sub * I_match)``
    without the full-molecule Tanimoto term. The gates are intended to be
    fixed evaluator parameters even when the training reward gates are tuned.
    """

    def __init__(
        self,
        target_smiles: str,
        tau_low: float = 0.3,
        tau_high: float = 0.7,
        gate_scale: float = 0.05,
        w_scaffold: float = 0.5,
        w_sub_dissim: float = 0.5,
        radius: int = 2,
        nBits: int = 2048,
        invalid_value: float = 0.0,
        use_generic_scaffold_query: bool = False,
        clip_output: bool = True,
        n_jobs: int = -1,
    ):
        """
        Initialize fixed-gate stage-3 meta metric.

        Args:
            target_smiles: Reference molecule SMILES
            tau_low: Fixed lower gate center for evaluator ``u``
            tau_high: Fixed upper gate center for evaluator ``v``
            gate_scale: Positive scale for both evaluator gates
            w_scaffold: Weight on Murcko scaffold similarity ``S``
            w_sub_dissim: Weight on substituent dissimilarity ``D_sub * I_match``
            radius: Morgan fingerprint radius
            nBits: Fingerprint size in bits
            invalid_value: Score for invalid SMILES
            use_generic_scaffold_query: Generic Murcko query for ``HasSubstructMatch``
            clip_output: Clip final score to [0, 1]
            n_jobs: Parallel threads for batch scoring
        """
        if gate_scale <= 0:
            raise ValueError(f"gate_scale must be positive, got {gate_scale}")
        self.target_smiles = target_smiles
        self.tau_low = tau_low
        self.tau_high = tau_high
        self.gate_scale = gate_scale
        self.w_scaffold = w_scaffold
        self.w_sub_dissim = w_sub_dissim
        self.radius = radius
        self.nBits = nBits
        self.invalid_value = invalid_value
        self.use_generic_scaffold_query = use_generic_scaffold_query
        self.clip_output = clip_output
        self.n_jobs = resolve_n_jobs(n_jobs)

        target_mol = Chem.MolFromSmiles(target_smiles)
        if target_mol is None:
            raise ValueError(f"Invalid target SMILES: {target_smiles}")

        target_scaffold = MurckoScaffold.GetScaffoldForMol(target_mol)
        if target_scaffold is None or target_scaffold.GetNumAtoms() == 0:
            raise ValueError(
                f"Failed to extract Murcko scaffold from target SMILES: {target_smiles}"
            )

        self.target_mol = target_mol
        self.target_scaffold = target_scaffold
        self.fp_gen = rdFingerprintGenerator.GetMorganGenerator(
            radius=radius, fpSize=nBits
        )
        self.target_scaffold_fp = self.fp_gen.GetFingerprint(target_scaffold)

        target_match = self.target_mol.GetSubstructMatch(self.target_scaffold)
        self._target_substituent_atoms = tuple(
            i for i in range(self.target_mol.GetNumAtoms()) if i not in target_match
        )

        if use_generic_scaffold_query:
            query_params = Chem.AdjustQueryParameters()
            query_params.makeAtomsGeneric = True
            self._scaffold_match_query = Chem.AdjustQueryProperties(
                target_scaffold, query_params
            )
        else:
            self._scaffold_match_query = target_scaffold

    def _score_single(self, smiles: str | None) -> float:
        """Compute fixed-gate stage-3 meta score for one molecule."""
        if smiles is None:
            return self.invalid_value

        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return self.invalid_value

        try:
            s = _murcko_scaffold_similarity(
                self.fp_gen,
                self.target_scaffold_fp,
                mol,
            )
            if s is None:
                return self.invalid_value

            u = _logistic_sigmoid((s - self.tau_low) / self.gate_scale)
            v = _logistic_sigmoid((s - self.tau_high) / self.gate_scale)
            match = 1.0 if mol.HasSubstructMatch(self._scaffold_match_query) else 0.0
            r_sub = _murcko_substituent_similarity(
                self.fp_gen,
                self.target_mol,
                self._target_substituent_atoms,
                self._scaffold_match_query,
                mol,
            )
            d_sub = 0.0 if not self._target_substituent_atoms else 1.0 - r_sub
            stage3_meta = (
                u * v * (self.w_scaffold * s + self.w_sub_dissim * d_sub * match)
            )
            if self.clip_output:
                stage3_meta = float(np.clip(stage3_meta, 0.0, 1.0))
            return float(stage3_meta)
        except Exception:
            return self.invalid_value

    def compute(self, smiles_list: list[str | None]) -> np.ndarray:
        """Compute fixed-gate stage-3 meta scores for a batch."""
        return parallel_score(smiles_list, self._score_single, self.n_jobs)

    @property
    def name(self) -> str:
        return "stage3_scaffold_decoration_meta"


class ScaffoldDecorationGapFixedMetric(ScaffoldDecorationGapMetric):
    """
    Stage-3 inner recipe with scaffold-only-target decoration fallback.

    For targets that have no atoms outside their Murcko scaffold, the
    substituent term becomes bounded decoration presence plus mild
    full-molecule novelty. Targets with real substituents keep the original
    scaffold_decoration_gap behavior.
    """

    def __init__(
        self,
        target_smiles: str,
        w_stage3_tanimoto: float = 0.1,
        w_stage3_scaffold: float = 0.45,
        w_stage3_sub_dissim: float = 0.45,
        radius: int = 2,
        nBits: int = 2048,
        invalid_value: float = 0.0,
        use_generic_scaffold_query: bool = False,
        clip_output: bool = True,
        decoration_presence_saturation_atoms: int | None = None,
        decoration_novelty_weight: float = 0.25,
        n_jobs: int = -1,
    ):
        super().__init__(
            target_smiles=target_smiles,
            w_stage3_tanimoto=w_stage3_tanimoto,
            w_stage3_scaffold=w_stage3_scaffold,
            w_stage3_sub_dissim=w_stage3_sub_dissim,
            radius=radius,
            nBits=nBits,
            invalid_value=invalid_value,
            use_generic_scaffold_query=use_generic_scaffold_query,
            clip_output=clip_output,
            n_jobs=n_jobs,
        )
        _validate_decoration_novelty_weight(decoration_novelty_weight)
        self.decoration_presence_saturation_atoms = decoration_presence_saturation_atoms
        self._decoration_presence_saturation_atoms = (
            _resolve_decoration_presence_saturation_atoms(
                self.target_scaffold,
                decoration_presence_saturation_atoms,
            )
        )
        self.decoration_novelty_weight = decoration_novelty_weight

    def _score_single(self, smiles: str | None) -> float:
        """Compute fixed stage-3 inner score for one molecule (thread-safe)."""
        if smiles is None:
            return self.invalid_value

        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return self.invalid_value

        try:
            mol_fp = self.fp_gen.GetFingerprint(mol)
            t = float(DataStructs.TanimotoSimilarity(self.target_mol_fp, mol_fp))

            s = _murcko_scaffold_similarity(
                self.fp_gen,
                self.target_scaffold_fp,
                mol,
            )
            if s is None:
                return self.invalid_value

            match = 1.0 if mol.HasSubstructMatch(self._scaffold_match_query) else 0.0
            r_sub = _murcko_substituent_similarity(
                self.fp_gen,
                self.target_mol,
                self._target_substituent_atoms,
                self._scaffold_match_query,
                mol,
            )
            if not self._target_substituent_atoms:
                d_sub = _scaffold_only_decoration_term(
                    self._scaffold_match_query,
                    mol,
                    t,
                    self._decoration_presence_saturation_atoms,
                    self.decoration_novelty_weight,
                )
            else:
                d_sub = 1.0 - r_sub

            r = (
                self.w_stage3_tanimoto * t
                + self.w_stage3_scaffold * s
                + self.w_stage3_sub_dissim * d_sub * match
            )
            if self.clip_output:
                r = float(np.clip(r, 0.0, 1.0))
            return float(r)
        except Exception:
            return self.invalid_value

    @property
    def name(self) -> str:
        return "scaffold_decoration_gap_fixed"


class ScaffoldSmartsDecorationMetric(Metric):
    """
    Scaffold-shape reward with molecule-similarity penalty.

    This metric favors molecules that match a genericized Murcko scaffold
    pattern (shape constraint) while discouraging high full-molecule
    similarity to the target (decoration diversity pressure).
    """

    def __init__(
        self,
        target_smiles: str,
        radius: int = 2,
        nBits: int = 2048,
        invalid_value: float = 0.0,
        shape_weight: float = 1.0,
        similarity_penalty_weight: float = 1.0,
        use_graded_match: bool = True,
        n_jobs: int = -1,
    ):
        """
        Initialize SMARTS scaffold-shape decoration metric.

        Args:
            target_smiles: SMILES string of the reference molecule
            radius: Morgan fingerprint radius
            nBits: Fingerprint size in bits
            invalid_value: Score to assign to invalid molecules
            shape_weight: Weight of scaffold-shape reward term
            similarity_penalty_weight: Weight of molecule similarity penalty
            use_graded_match: Use graded shape matching when available
            n_jobs: Number of parallel threads for per-molecule scoring.
                -1 uses all available cores (default), 1 disables parallelism.
        """
        self.target_smiles = target_smiles
        self.radius = radius
        self.nBits = nBits
        self.invalid_value = invalid_value
        self.shape_weight = shape_weight
        self.similarity_penalty_weight = similarity_penalty_weight
        self.use_graded_match = use_graded_match
        self.n_jobs = resolve_n_jobs(n_jobs)

        target_mol = Chem.MolFromSmiles(target_smiles)
        if target_mol is None:
            raise ValueError(f"Invalid target SMILES: {target_smiles}")

        target_scaffold = MurckoScaffold.GetScaffoldForMol(target_mol)
        if target_scaffold is None or target_scaffold.GetNumAtoms() == 0:
            raise ValueError(
                f"Failed to extract Murcko scaffold from target SMILES: {target_smiles}"
            )

        self.target_scaffold = target_scaffold
        self.target_scaffold_num_atoms = target_scaffold.GetNumAtoms()

        query_params = Chem.AdjustQueryParameters()
        query_params.makeAtomsGeneric = True
        self.generic_scaffold_query = Chem.AdjustQueryProperties(
            target_scaffold, query_params
        )
        self.generic_scaffold_smarts = Chem.MolToSmarts(self.generic_scaffold_query)

        self.fp_gen = rdFingerprintGenerator.GetMorganGenerator(
            radius=radius, fpSize=nBits
        )
        self.target_mol_fp = self.fp_gen.GetFingerprint(target_mol)

    def _binary_shape_reward(self, mol: Chem.Mol) -> float:
        """
        Compute binary SMARTS scaffold match reward.

        Args:
            mol: Candidate molecule

        Returns:
            1.0 if generic scaffold SMARTS matches, else 0.0
        """
        return 1.0 if mol.HasSubstructMatch(self.generic_scaffold_query) else 0.0

    def _graded_shape_reward(self, mol: Chem.Mol) -> float:
        """
        Compute graded scaffold-shape reward via MCS coverage.

        Args:
            mol: Candidate molecule

        Returns:
            Scaffold coverage ratio in [0, 1], or binary fallback on failure.
        """
        if not self.use_graded_match:
            return self._binary_shape_reward(mol)

        try:
            mcs_result = rdFMCS.FindMCS(
                [self.target_scaffold, mol],
                atomCompare=rdFMCS.AtomCompare.CompareAny,
                bondCompare=rdFMCS.BondCompare.CompareAny,
                ringMatchesRingOnly=True,
                completeRingsOnly=True,
                timeout=1,
            )
            if mcs_result.canceled or mcs_result.numAtoms <= 0:
                return self._binary_shape_reward(mol)

            return float(
                np.clip(
                    mcs_result.numAtoms / max(self.target_scaffold_num_atoms, 1),
                    0.0,
                    1.0,
                )
            )
        except Exception:
            return self._binary_shape_reward(mol)

    def _score_single(self, smiles: str | None) -> float:
        """Compute score for one molecule (thread-safe)."""
        if smiles is None:
            return self.invalid_value

        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return self.invalid_value

        try:
            shape_reward = self._graded_shape_reward(mol)
            mol_fp = self.fp_gen.GetFingerprint(mol)
            mol_similarity = DataStructs.TanimotoSimilarity(self.target_mol_fp, mol_fp)

            combined_score = (
                self.shape_weight * shape_reward
                - self.similarity_penalty_weight * mol_similarity
            )
            return float(np.clip(max(0.0, combined_score), 0.0, 1.0))
        except Exception:
            return self.invalid_value

    def compute(self, smiles_list: list[str | None]) -> np.ndarray:
        """Compute SMARTS scaffold-shape decoration scores."""
        return parallel_score(smiles_list, self._score_single, self.n_jobs)

    @property
    def name(self) -> str:
        return "scaffold_smarts_decoration"


# Auto-register similarity metrics
MetricRegistry.register("tanimoto_similarity", TanimotoSimilarityMetric)
MetricRegistry.register("max_tanimoto_similarity", MaxTanimotoSimilarityMetric)
MetricRegistry.register("dissimilarity", DissimilarityMetric)
MetricRegistry.register("scaffold_similarity", ScaffoldSimilarityMetric)
MetricRegistry.register(
    "scaffold_decoration_gap_legacy", ScaffoldDecorationGapLegacyMetric
)
MetricRegistry.register("scaffold_smarts_decoration", ScaffoldSmartsDecorationMetric)
MetricRegistry.register(
    "adaptive_scaffold_substituent", AdaptiveScaffoldSubstituentMetric
)
MetricRegistry.register("staged_adaptive_similarity", StagedAdaptiveSimilarityMetric)
MetricRegistry.register("scaffold_decoration_gap", ScaffoldDecorationGapMetric)
MetricRegistry.register(
    "stage3_scaffold_decoration_meta", Stage3ScaffoldDecorationMetaMetric
)
MetricRegistry.register(
    "staged_adaptive_similarity_fixed", StagedAdaptiveSimilarityFixedMetric
)
MetricRegistry.register(
    "scaffold_decoration_gap_fixed", ScaffoldDecorationGapFixedMetric
)
