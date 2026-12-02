"""
RDKit descriptor-based metrics for molecular properties.

These metrics compute standard molecular descriptors using RDKit.
Each metric handles invalid SMILES gracefully by returning a penalty value.
"""

import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors

from .base import Metric
from .registry import MetricRegistry


class QEDMetric(Metric):
    """
    Quantitative Estimate of Drug-likeness (QED).

    Ranges from 0 (not drug-like) to 1 (very drug-like).
    Higher values indicate better drug-likeness.

    Reference: Bickerton et al., Nature Chemistry 2012
    """

    def __init__(self, invalid_value: float = 0.0):
        """
        Initialize QED metric.

        Args:
            invalid_value: Score to assign to invalid molecules
        """
        self.invalid_value = invalid_value

    def compute(self, smiles_list: list[str | None]) -> np.ndarray:
        """Compute QED scores for a batch of molecules."""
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
                    scores[i] = Descriptors.qed(mol)
                except Exception:
                    scores[i] = self.invalid_value

        return scores

    @property
    def name(self) -> str:
        return "qed"


class MolLogPMetric(Metric):
    """
    Wildman-Crippen LogP (lipophilicity).

    Estimates the partition coefficient (octanol/water).
    Typical range: -2 to 6 for drug-like molecules.
    """

    def __init__(self, invalid_value: float = 0.0):
        """
        Initialize MolLogP metric.

        Args:
            invalid_value: Score to assign to invalid molecules
        """
        self.invalid_value = invalid_value

    def compute(self, smiles_list: list[str | None]) -> np.ndarray:
        """Compute MolLogP for a batch of molecules."""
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
                    scores[i] = Descriptors.MolLogP(mol)
                except Exception:
                    scores[i] = self.invalid_value

        return scores

    @property
    def name(self) -> str:
        return "mol_logp"


class MolWtMetric(Metric):
    """
    Molecular weight in Daltons.

    Typical range: 150-500 Da for drug-like molecules.
    """

    def __init__(self, invalid_value: float = 0.0):
        """
        Initialize MolWt metric.

        Args:
            invalid_value: Score to assign to invalid molecules
        """
        self.invalid_value = invalid_value

    def compute(self, smiles_list: list[str | None]) -> np.ndarray:
        """Compute molecular weight for a batch of molecules."""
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
                    scores[i] = Descriptors.MolWt(mol)
                except Exception:
                    scores[i] = self.invalid_value

        return scores

    @property
    def name(self) -> str:
        return "mol_wt"


class TPSAMetric(Metric):
    """
    Topological Polar Surface Area (TPSA) in Ų.

    Measures the surface area of polar atoms.
    Typical range: 20-140 Ų for drug-like molecules.
    Lower TPSA generally correlates with better membrane permeability.
    """

    def __init__(self, invalid_value: float = 0.0):
        """
        Initialize TPSA metric.

        Args:
            invalid_value: Score to assign to invalid molecules
        """
        self.invalid_value = invalid_value

    def compute(self, smiles_list: list[str | None]) -> np.ndarray:
        """Compute TPSA for a batch of molecules."""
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
                    scores[i] = Descriptors.TPSA(mol)
                except Exception:
                    scores[i] = self.invalid_value

        return scores

    @property
    def name(self) -> str:
        return "tpsa"


class NumHBDMetric(Metric):
    """
    Number of hydrogen bond donors.

    Counts NH and OH groups. Part of Lipinski's Rule of Five.
    Typical range: 0-5 for drug-like molecules.
    """

    def __init__(self, invalid_value: float = 0.0):
        """
        Initialize NumHBD metric.

        Args:
            invalid_value: Score to assign to invalid molecules
        """
        self.invalid_value = invalid_value

    def compute(self, smiles_list: list[str | None]) -> np.ndarray:
        """Compute number of H-bond donors for a batch of molecules."""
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
                    scores[i] = Descriptors.NumHDonors(mol)
                except Exception:
                    scores[i] = self.invalid_value

        return scores

    @property
    def name(self) -> str:
        return "num_hbd"


class NumHBAMetric(Metric):
    """
    Number of hydrogen bond acceptors.

    Counts N and O atoms. Part of Lipinski's Rule of Five.
    Typical range: 0-10 for drug-like molecules.
    """

    def __init__(self, invalid_value: float = 0.0):
        """
        Initialize NumHBA metric.

        Args:
            invalid_value: Score to assign to invalid molecules
        """
        self.invalid_value = invalid_value

    def compute(self, smiles_list: list[str | None]) -> np.ndarray:
        """Compute number of H-bond acceptors for a batch of molecules."""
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
                    scores[i] = Descriptors.NumHAcceptors(mol)
                except Exception:
                    scores[i] = self.invalid_value

        return scores

    @property
    def name(self) -> str:
        return "num_hba"


class NumRotatableBondsMetric(Metric):
    """
    Number of rotatable bonds.

    Measures molecular flexibility. High values may indicate
    poor oral bioavailability.
    Typical range: 0-10 for drug-like molecules.
    """

    def __init__(self, invalid_value: float = 0.0):
        """
        Initialize NumRotatableBonds metric.

        Args:
            invalid_value: Score to assign to invalid molecules
        """
        self.invalid_value = invalid_value

    def compute(self, smiles_list: list[str | None]) -> np.ndarray:
        """Compute number of rotatable bonds for a batch of molecules."""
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
                    scores[i] = Descriptors.NumRotatableBonds(mol)
                except Exception:
                    scores[i] = self.invalid_value

        return scores

    @property
    def name(self) -> str:
        return "num_rotatable_bonds"


class NumRingsMetric(Metric):
    """
    Total number of rings in the molecule.

    Includes both aromatic and aliphatic rings.
    """

    def __init__(self, invalid_value: float = 0.0):
        """
        Initialize NumRings metric.

        Args:
            invalid_value: Score to assign to invalid molecules
        """
        self.invalid_value = invalid_value

    def compute(self, smiles_list: list[str | None]) -> np.ndarray:
        """Compute number of rings for a batch of molecules."""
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
                    scores[i] = Descriptors.RingCount(mol)
                except Exception:
                    scores[i] = self.invalid_value

        return scores

    @property
    def name(self) -> str:
        return "num_rings"


class NumAromaticRingsMetric(Metric):
    """
    Number of aromatic rings in the molecule.

    Counts only aromatic rings (e.g., benzene, pyridine).
    """

    def __init__(self, invalid_value: float = 0.0):
        """
        Initialize NumAromaticRings metric.

        Args:
            invalid_value: Score to assign to invalid molecules
        """
        self.invalid_value = invalid_value

    def compute(self, smiles_list: list[str | None]) -> np.ndarray:
        """Compute number of aromatic rings for a batch of molecules."""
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
                    scores[i] = Descriptors.NumAromaticRings(mol)
                except Exception:
                    scores[i] = self.invalid_value

        return scores

    @property
    def name(self) -> str:
        return "num_aromatic_rings"


# Auto-register all descriptor metrics
MetricRegistry.register("qed", QEDMetric)
MetricRegistry.register("mol_logp", MolLogPMetric)
MetricRegistry.register("mol_wt", MolWtMetric)
MetricRegistry.register("tpsa", TPSAMetric)
MetricRegistry.register("num_hbd", NumHBDMetric)
MetricRegistry.register("num_hba", NumHBAMetric)
MetricRegistry.register("num_rotatable_bonds", NumRotatableBondsMetric)
MetricRegistry.register("num_rings", NumRingsMetric)
MetricRegistry.register("num_aromatic_rings", NumAromaticRingsMetric)
