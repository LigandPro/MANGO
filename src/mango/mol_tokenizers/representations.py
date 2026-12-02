"""Molecular representation layer: molecule ↔ string conversion."""

from abc import ABC, abstractmethod

import deepsmiles
import selfies
from rdkit import Chem

from .ais_codec import AISCodecVersion, AISNormalizer, create_ais_codec


class MolecularRepresentation(ABC):
    """Base class for molecular string representations."""

    @abstractmethod
    def validate(self, string: str) -> bool:
        """
        Check if string is valid in this representation.

        Args:
            string: String to validate

        Returns:
            True if valid, False otherwise
        """

    @abstractmethod
    def canonicalize(self, string: str) -> str:
        """
        Convert string to canonical form.

        Args:
            string: String to canonicalize

        Returns:
            Canonical form of the string
        """

    def join_tokens(self, tokens: list[str]) -> str:
        """
        Join tokens back into a string.

        Default implementation joins without separator.
        Override for representations that need special joining (e.g., AIS with spaces).

        Args:
            tokens: List of tokens

        Returns:
            Joined string
        """
        return "".join(tokens)

    @property
    def config(self) -> dict:
        """Serializable representation-specific configuration."""
        return {}

    @abstractmethod
    def convert_to_smiles(self, string: str) -> str:
        """
        Convert from this representation to SMILES.

        Args:
            string: String in this representation format

        Returns:
            SMILES string

        Raises:
            ValueError: If conversion fails or string is invalid
        """

    @property
    @abstractmethod
    def name(self) -> str:
        """
        Get representation name.

        Returns:
            Name identifier (e.g., 'smiles', 'selfies', 'atom_in_smiles')
        """


class SMILESRepresentation(MolecularRepresentation):
    """SMILES molecular representation."""

    def validate(self, smiles: str) -> bool:
        """
        Validate SMILES string using RDKit.

        Args:
            smiles: SMILES string to validate

        Returns:
            True if valid SMILES, False otherwise
        """
        try:
            mol = Chem.MolFromSmiles(smiles)
            return mol is not None
        except Exception:
            return False

    def canonicalize(self, smiles: str) -> str:
        """
        Convert SMILES to canonical form.

        Args:
            smiles: SMILES string to canonicalize

        Returns:
            Canonical SMILES string

        Raises:
            ValueError: If SMILES is invalid
        """
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            raise ValueError(f"Invalid SMILES: {smiles}")
        return Chem.MolToSmiles(mol, canonical=True)

    def convert_from_smiles(self, smiles: str) -> str:
        """
        SMILES to SMILES is identity (just validate and canonicalize).

        Args:
            smiles: Input SMILES string

        Returns:
            Canonical SMILES string
        """
        return self.canonicalize(smiles)

    def convert_to_smiles(self, smiles: str) -> str:
        """
        SMILES to SMILES is identity (just return as-is).

        Args:
            smiles: Input SMILES string

        Returns:
            Same SMILES string
        """
        return smiles

    @property
    def name(self) -> str:
        return "smiles"


class SELFIESRepresentation(MolecularRepresentation):
    """SELFIES molecular representation."""

    def __init__(self) -> None:
        super().__init__()
        selfies.set_semantic_constraints("hypervalent")

    def validate(self, selfies_str: str) -> bool:
        """
        Validate SELFIES string.

        Args:
            selfies_str: SELFIES string to validate

        Returns:
            True if valid SELFIES, False otherwise
        """
        try:
            import selfies as sf

            symbols = list(sf.split_selfies(selfies_str))
            return len(symbols) > 0
        except Exception:
            return False

    def canonicalize(self, selfies_str: str) -> str:
        """
        SELFIES are already canonical, return as-is.

        Args:
            selfies_str: SELFIES string

        Returns:
            Same SELFIES string
        """
        return selfies_str

    def convert_from_smiles(self, smiles: str) -> str:
        """
        Convert SMILES to SELFIES.

        Args:
            smiles: Input SMILES string

        Returns:
            SELFIES string

        Raises:
            ValueError: If SMILES is invalid or conversion fails
        """
        try:
            import selfies as sf

            # Validate SMILES first
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                raise ValueError(f"Invalid SMILES: {smiles}")

            # Convert to canonical SMILES first
            canonical_smiles = Chem.MolToSmiles(mol)

            # Convert to SELFIES
            selfies_str = sf.encoder(canonical_smiles)
            return selfies_str
        except Exception as e:
            raise ValueError(
                f"Failed to convert SMILES '{smiles}' to SELFIES: {e}"
            ) from e

    def convert_to_smiles(self, selfies_str: str) -> str:
        """
        Convert SELFIES to SMILES.

        Args:
            selfies_str: Input SELFIES string

        Returns:
            SMILES string

        Raises:
            ValueError: If SELFIES is invalid or conversion fails
        """
        try:
            import selfies as sf

            # Decode SELFIES to SMILES
            smiles = sf.decoder(selfies_str)

            # Validate the resulting SMILES
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                raise ValueError(f"SELFIES decoded to invalid SMILES: {smiles}")

            return smiles
        except Exception as e:
            raise ValueError(
                f"Failed to convert SELFIES '{selfies_str}' to SMILES: {e}"
            ) from e

    @property
    def name(self) -> str:
        return "selfies"


class AtomInSmilesRepresentation(MolecularRepresentation):
    """Atom-in-SMILES molecular representation.

    Note: AIS tokens are space-separated. Use join_tokens() to properly reconstruct.
    """

    def __init__(
        self,
        codec_version: AISCodecVersion = "legacy_v1",
        normalizer: AISNormalizer | None = None,
    ) -> None:
        self.codec = create_ais_codec(codec_version, normalizer)

    @property
    def config(self) -> dict:
        """Return versioned codec metadata for tokenizer serialization."""
        return self.codec.config

    def validate(self, ais_string: str) -> bool:
        """
        Validate Atom-in-SMILES string by decoding to SMILES.

        Note: We patched ais.decode() to correctly handle unusual atoms (Se, Si, As, etc.)
        by adding brackets where needed. Now we can reliably validate by round-trip.

        Args:
            ais_string: Atom-in-SMILES string to validate

        Returns:
            True if valid AIS, False otherwise
        """
        return self.codec.validate(ais_string)

    def canonicalize(self, ais_string: str) -> str:
        """
        Atom-in-SMILES is already at atom level, return as-is.

        Args:
            ais_string: Atom-in-SMILES string

        Returns:
            Same AIS string
        """
        return ais_string

    def convert_from_smiles(self, smiles: str) -> str:
        """
        Convert SMILES to Atom-in-SMILES.

        Args:
            smiles: Input SMILES string

        Returns:
            Atom-in-SMILES string

        Raises:
            ValueError: If SMILES is invalid or conversion fails
        """
        try:
            return self.codec.encode(smiles)
        except Exception as e:
            raise ValueError(f"Failed to convert SMILES '{smiles}' to AIS: {e}") from e

    def randomize(self, ais_string: str) -> str:
        """Generate a randomized AIS traversal using this representation's codec."""
        try:
            return self.codec.randomize(ais_string)
        except Exception as e:
            raise ValueError(f"Failed to randomize AIS '{ais_string}': {e}") from e

    def join_tokens(self, tokens: list[str]) -> str:
        """
        Join AIS tokens with spaces (required for proper decoding).

        Args:
            tokens: List of AIS tokens

        Returns:
            Space-separated AIS string
        """
        return " ".join(tokens)

    def convert_to_smiles(self, ais_string: str) -> str:
        """
        Convert Atom-in-SMILES to SMILES.

        Args:
            ais_string: Input Atom-in-SMILES string

        Returns:
            SMILES string

        Raises:
            ValueError: If AIS is invalid or conversion fails
        """
        try:
            return self.codec.decode(ais_string)
        except Exception as e:
            raise ValueError(
                f"Failed to convert AIS '{ais_string}' to SMILES: {e}"
            ) from e

    @property
    def name(self) -> str:
        return "atom_in_smiles"


class DeepSmilesRepresentation(MolecularRepresentation):
    """DeepSMILES molecular representation."""

    def __init__(self) -> None:
        super().__init__()
        self.converter = deepsmiles.Converter(rings=True, branches=True)

    def validate(self, deepsmiles_str: str) -> bool:
        """
        Validate DeepSMILES string.

        Args:
            deepsmiles_str: DeepSMILES string to validate

        Returns:
            True if valid DeepSMILES, False otherwise
        """
        try:
            smiles = self.converter.decode(deepsmiles_str)
            mol = Chem.MolFromSmiles(smiles)
            return mol is not None
        except Exception:
            return False

    def canonicalize(self, deepsmiles_str: str) -> str:
        """
        Canonicalize DeepSMILES string.

        Args:
            deepsmiles_str: DeepSMILES string

        Returns:
            Canonical DeepSMILES string
        """
        try:
            smiles = self.converter.decode(deepsmiles_str)
            mol = Chem.MolFromSmiles(smiles)
            canonical_smiles = Chem.MolToSmiles(mol, canonical=True)
            canonical_deepsmiles = self.converter.encode(canonical_smiles)
            return canonical_deepsmiles
        except Exception:
            return deepsmiles_str

    def convert_from_smiles(self, smiles: str) -> str:
        """
        Convert SMILES to DeepSMILES.

        Args:
            smiles: Input SMILES string

        Returns:
            DeepSMILES string

        Raises:
            ValueError: If SMILES is invalid or conversion fails
        """
        try:
            # Validate SMILES first
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                raise ValueError(f"Invalid SMILES: {smiles}")

            # Convert to canonical SMILES first
            canonical_smiles = Chem.MolToSmiles(mol, canonical=True)

            # Convert to DeepSMILES
            deepsmiles_str = self.converter.encode(canonical_smiles)
            return deepsmiles_str
        except Exception as e:
            raise ValueError(
                f"Failed to convert SMILES '{smiles}' to DeepSMILES: {e}"
            ) from e

    def convert_to_smiles(self, deepsmiles_str: str) -> str:
        """
        Convert DeepSMILES to SMILES.

        Args:
            deepsmiles_str: Input DeepSMILES string

        Returns:
            SMILES string

        Raises:
            ValueError: If DeepSMILES is invalid or conversion fails
        """
        try:
            # Decode DeepSMILES to SMILES
            smiles = self.converter.decode(deepsmiles_str)

            # Validate the resulting SMILES
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                raise ValueError(f"DeepSMILES decoded to invalid SMILES: {smiles}")

            return smiles
        except Exception as e:
            raise ValueError(
                f"Failed to convert DeepSMILES '{deepsmiles_str}' to SMILES: {e}"
            ) from e

    @property
    def name(self) -> str:
        return "deepsmiles"


class SafeRepresentation(MolecularRepresentation):
    """SAFE (Sequential Attachment-based Fragment Embedding) molecular representation."""

    def __init__(self) -> None:
        super().__init__()
        from safe.converter import SAFEConverter

        self._converter = SAFEConverter(slicer="brics", ignore_stereo=True)

    def validate(self, safe_str: str) -> bool:
        """
        Validate SAFE string.

        Args:
            safe_str: SAFE string to validate

        Returns:
            True if valid SAFE, False otherwise
        """
        try:
            smiles = self._converter.decoder(safe_str)
            mol = Chem.MolFromSmiles(smiles)
            return mol is not None
        except Exception:
            return False

    def canonicalize(self, safe_str: str) -> str:
        """
        Canonicalize SAFE string.

        Args:
            safe_str: SAFE string

        Returns:
            Canonical SAFE string
        """
        try:
            smiles = self._converter.decoder(safe_str)
            mol = Chem.MolFromSmiles(smiles)
            canonical_smiles = Chem.MolToSmiles(mol, canonical=True)
            canonical_safe = self._converter.encoder(canonical_smiles, allow_empty=True)
            return canonical_safe
        except Exception:
            return safe_str

    def convert_from_smiles(self, smiles: str) -> str:
        """
        Convert SMILES to SAFE.

        Args:
            smiles: Input SMILES string

        Returns:
            SAFE string

        Raises:
            ValueError: If SMILES is invalid or conversion fails
        """
        try:
            # Validate SMILES first
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                raise ValueError(f"Invalid SMILES: {smiles}")

            # Convert to canonical SMILES first
            canonical_smiles = Chem.MolToSmiles(mol, canonical=True)

            # Convert to SAFE (allow_empty for simple molecules without BRICS bonds)
            safe_str = self._converter.encoder(canonical_smiles, allow_empty=True)
            return safe_str
        except Exception as e:
            raise ValueError(f"Failed to convert SMILES '{smiles}' to SAFE: {e}") from e

    def convert_to_smiles(self, safe_str: str) -> str:
        """
        Convert SAFE to SMILES.

        Args:
            safe_str: Input SAFE string

        Returns:
            SMILES string

        Raises:
            ValueError: If SAFE is invalid or conversion fails
        """
        try:
            # Decode SAFE to SMILES
            smiles = self._converter.decoder(safe_str)

            # Validate the resulting SMILES
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                raise ValueError(f"SAFE decoded to invalid SMILES: {smiles}")

            return smiles
        except Exception as e:
            raise ValueError(
                f"Failed to convert SAFE '{safe_str}' to SMILES: {e}"
            ) from e

    @property
    def name(self) -> str:
        return "safe"
