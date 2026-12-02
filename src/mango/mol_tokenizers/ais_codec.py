"""Versioned Atom-in-SMILES codecs owned by MANGO.

The v2 codec deliberately stores the complete bracket-atom SMILES spelling inside
each contextual AIS token.  Decoding therefore does not need to guess whether an
element, isotope, charge, hydrogen count, or radical requires brackets.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

import atomInSmiles as legacy_ais  # noqa: N813
from rdkit import Chem, rdBase
from rdkit.Chem.MolStandardize import rdMolStandardize

AISCodecVersion = Literal["legacy_v1", "mango_v2"]
AISNormalizer = Literal["none", "rdkit_normalizer_v1"]

_MAPPED_ATOM = re.compile(r"\[[^\[\]]*:(\d+)\]")
_V2_ATOM = re.compile(r"^\[(\[[^\[\]]+\]);(R|!R);((?:[A-Z][a-z]?)*)\]$")
_NEIGHBOR = re.compile(r"[A-Z][a-z]?")
_STRUCTURAL = re.compile(r"(?:%\d{2}|\d|->|<-|[().=#\-+\\/:~@?$])")
_ATOM_MAP = re.compile(r":\d+\]$")
_RDKIT_NORMALIZER = rdMolStandardize.Normalizer()


class AISCodecError(ValueError):
    """Raised when AIS conversion cannot be completed without information loss."""


@dataclass(frozen=True)
class NormalizationResult:
    """Result of the versioned pre-AIS normalization step."""

    mol: Chem.Mol
    input_smiles: str
    normalized_smiles: str
    changed: bool


def _canonical_smiles(mol: Chem.Mol) -> str:
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)


def _stereo_signature(mol: Chem.Mol) -> tuple[tuple[str, ...], tuple[int, ...]]:
    Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
    atom_stereo = tuple(
        sorted(
            label
            for _, label in Chem.FindMolChiralCenters(
                mol, includeUnassigned=False, includeCIP=True
            )
        )
    )
    bond_stereo = tuple(
        sorted(
            int(bond.GetStereo())
            for bond in mol.GetBonds()
            if bond.GetStereo() != Chem.BondStereo.STEREONONE
        )
    )
    return atom_stereo, bond_stereo


def _normalization_invariants(mol: Chem.Mol) -> tuple:
    atoms = tuple(
        sorted(
            (
                atom.GetAtomicNum(),
                atom.GetIsotope(),
                atom.GetNumRadicalElectrons(),
            )
            for atom in mol.GetAtoms()
        )
    )
    return (
        atoms,
        len(Chem.GetMolFrags(mol)),
        Chem.GetFormalCharge(mol),
        _stereo_signature(mol),
    )


def normalize_smiles(
    smiles: str, normalizer: AISNormalizer = "rdkit_normalizer_v1"
) -> NormalizationResult:
    """Parse and optionally apply guarded RDKit functional-group normalization."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise AISCodecError(f"Invalid SMILES: {smiles}")
    input_smiles = _canonical_smiles(mol)
    if normalizer == "none":
        return NormalizationResult(mol, input_smiles, input_smiles, False)
    if normalizer != "rdkit_normalizer_v1":
        raise AISCodecError(f"Unsupported AIS normalizer: {normalizer}")

    before = _normalization_invariants(mol)
    normalized = _RDKIT_NORMALIZER.normalize(Chem.Mol(mol))
    Chem.SanitizeMol(normalized)
    after = _normalization_invariants(normalized)
    if before != after:
        raise AISCodecError(
            "AIS normalization changed atoms, fragments, total charge, radicals, or stereo"
        )
    normalized_smiles = _canonical_smiles(normalized)

    # A versioned normalizer must be idempotent in the pinned environment.
    repeated = _RDKIT_NORMALIZER.normalize(Chem.Mol(normalized))
    Chem.SanitizeMol(repeated)
    if _canonical_smiles(repeated) != normalized_smiles:
        raise AISCodecError("AIS normalization is not idempotent")
    return NormalizationResult(
        normalized, input_smiles, normalized_smiles, normalized_smiles != input_smiles
    )


def _lex_mapped_smiles(smiles: str) -> list[tuple[str, int | None]]:
    """Exhaustively lex mapped SMILES, preserving multi-digit ring closures."""
    tokens: list[tuple[str, int | None]] = []
    position = 0
    while position < len(smiles):
        atom_match = _MAPPED_ATOM.match(smiles, position)
        if atom_match:
            token = atom_match.group(0)
            tokens.append((token, int(atom_match.group(1))))
            position = atom_match.end()
            continue
        structural_match = _STRUCTURAL.match(smiles, position)
        if structural_match:
            tokens.append((structural_match.group(0), None))
            position = structural_match.end()
            continue
        raise AISCodecError(
            f"Unmatched mapped-SMILES text at offset {position}: {smiles[position : position + 20]!r}"
        )
    return tokens


def _mapped_traversal_smiles(mol: Chem.Mol, canonical: bool) -> tuple[Chem.Mol, str]:
    """Return a molecule and SMILES traversal with collision-free 1-based maps."""
    if canonical:
        ordered_smiles = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
    else:
        ordered_smiles = Chem.MolToSmiles(
            mol, canonical=False, doRandom=True, isomericSmiles=True
        )
    ordered = Chem.MolFromSmiles(ordered_smiles)
    if ordered is None:
        raise AISCodecError("RDKit failed to parse its own SMILES output")
    for atom in ordered.GetAtoms():
        atom.SetAtomMapNum(atom.GetIdx() + 1)
    mapped = Chem.MolToSmiles(ordered, canonical=False, isomericSmiles=True)
    return ordered, mapped


class MANGOAISCodecV2:
    """Loss-aware Atom-in-SMILES v2 encoder and decoder."""

    version: AISCodecVersion = "mango_v2"

    def __init__(self, normalizer: AISNormalizer = "rdkit_normalizer_v1") -> None:
        self.normalizer = normalizer

    @property
    def config(self) -> dict[str, str | int]:
        """Serializable representation configuration."""
        return {
            "codec": "mango_ais",
            "codec_version": 2,
            "normalizer": self.normalizer,
            "normalizer_version": 1 if self.normalizer != "none" else 0,
            "rdkit_version": rdBase.rdkitVersion,
        }

    def normalize(self, smiles: str) -> NormalizationResult:
        """Normalize a SMILES string according to this codec's policy."""
        return normalize_smiles(smiles, self.normalizer)

    def encode(self, smiles: str, *, canonical: bool = True) -> str:
        """Encode SMILES as space-separated AIS v2 tokens."""
        normalized = self.normalize(smiles)
        ordered, mapped_smiles = _mapped_traversal_smiles(normalized.mol, canonical)
        ais_tokens: list[str] = []
        seen_maps: set[int] = set()
        for token, atom_map in _lex_mapped_smiles(mapped_smiles):
            if atom_map is None:
                ais_tokens.append(token)
                continue
            if atom_map in seen_maps or not 1 <= atom_map <= ordered.GetNumAtoms():
                raise AISCodecError(
                    f"Invalid or repeated temporary atom map: {atom_map}"
                )
            seen_maps.add(atom_map)
            atom = ordered.GetAtomWithIdx(atom_map - 1)
            atom_payload = _ATOM_MAP.sub("]", token)
            ring = "R" if atom.IsInRing() else "!R"
            neighbors = "".join(
                sorted(neighbor.GetSymbol() for neighbor in atom.GetNeighbors())
            )
            ais_tokens.append(f"[{atom_payload};{ring};{neighbors}]")
        if len(seen_maps) != ordered.GetNumAtoms():
            raise AISCodecError(
                "Mapped traversal did not contain every atom exactly once"
            )
        encoded = " ".join(ais_tokens)
        self._assert_round_trip(normalized.mol, encoded)
        return encoded

    def _parse(self, ais_string: str) -> tuple[str, list[tuple[str, str]]]:
        if not ais_string or ais_string.strip() != ais_string:
            raise AISCodecError("AIS must be a non-empty, trimmed string")
        smiles_tokens: list[str] = []
        contexts: list[tuple[str, str]] = []
        for token in ais_string.split(" "):
            if not token:
                raise AISCodecError("AIS tokens must be separated by one space")
            atom_match = _V2_ATOM.fullmatch(token)
            if atom_match:
                payload, ring, neighbors = atom_match.groups()
                if "".join(_NEIGHBOR.findall(neighbors)) != neighbors:
                    raise AISCodecError(f"Malformed AIS neighbor signature: {token}")
                smiles_tokens.append(payload)
                contexts.append((ring, neighbors))
            elif _STRUCTURAL.fullmatch(token):
                smiles_tokens.append(token)
            else:
                raise AISCodecError(f"Malformed AIS v2 token: {token}")
        return "".join(smiles_tokens), contexts

    def decode(self, ais_string: str, *, validate_context: bool = False) -> str:
        """Decode AIS v2, rejecting malformed grammar and invalid SMILES."""
        smiles, contexts = self._parse(ais_string)
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            raise AISCodecError(f"AIS v2 decoded to invalid SMILES: {smiles}")
        if len(contexts) != mol.GetNumAtoms():
            raise AISCodecError("AIS atom-token count differs from decoded atom count")
        if validate_context:
            for atom, (ring, neighbors) in zip(mol.GetAtoms(), contexts, strict=True):
                expected_ring = "R" if atom.IsInRing() else "!R"
                expected_neighbors = "".join(
                    sorted(neighbor.GetSymbol() for neighbor in atom.GetNeighbors())
                )
                if (ring, neighbors) != (expected_ring, expected_neighbors):
                    raise AISCodecError(
                        "AIS context does not match decoded molecular structure"
                    )
        return Chem.MolToSmiles(mol, canonical=False, isomericSmiles=True)

    def validate(self, ais_string: str) -> bool:
        """Return whether syntax, structure, and contextual labels are consistent."""
        try:
            self.decode(ais_string, validate_context=True)
            return True
        except Exception:
            return False

    def randomize(self, ais_string: str) -> str:
        """Return a randomized traversal of the same normalized molecule."""
        smiles = self.decode(ais_string, validate_context=True)
        return self.encode(smiles, canonical=False)

    def _assert_round_trip(self, source: Chem.Mol, ais_string: str) -> None:
        decoded = self.decode(ais_string, validate_context=True)
        target = Chem.MolFromSmiles(decoded)
        if target is None or _canonical_smiles(source) != _canonical_smiles(target):
            raise AISCodecError("AIS v2 chemical round-trip mismatch")


class LegacyAISCodecV1:
    """Compatibility adapter for historical, unversioned AIS artifacts."""

    version: AISCodecVersion = "legacy_v1"
    normalizer: AISNormalizer = "none"

    @property
    def config(self) -> dict[str, str | int]:
        return {
            "codec": "external_atominsmiles",
            "codec_version": 1,
            "normalizer": "none",
            "normalizer_version": 0,
        }

    def encode(self, smiles: str, *, canonical: bool = True) -> str:
        if Chem.MolFromSmiles(smiles) is None:
            raise AISCodecError(f"Invalid SMILES: {smiles}")
        if canonical:
            encoded = legacy_ais.encode(smiles)
        else:
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                raise AISCodecError(f"Invalid SMILES: {smiles}")
            random_smiles = Chem.MolToSmiles(mol, doRandom=True)
            mapped = Chem.MolFromSmiles(random_smiles)
            if mapped is None:
                raise AISCodecError("Could not parse randomized SMILES")
            for atom in mapped.GetAtoms():
                atom.SetAtomMapNum(atom.GetIdx())
            encoded = legacy_ais.encode(Chem.MolToSmiles(mapped), with_atomMap=True)
        if not encoded:
            raise AISCodecError("Legacy atomInSmiles encoder returned no output")
        return encoded

    def decode(self, ais_string: str, *, validate_context: bool = False) -> str:
        del validate_context
        decoded = legacy_ais.decode(ais_string)
        if not decoded or Chem.MolFromSmiles(decoded) is None:
            raise AISCodecError("Legacy AIS decoded to invalid SMILES")
        return decoded

    def validate(self, ais_string: str) -> bool:
        try:
            self.decode(ais_string)
            return True
        except Exception:
            return False

    def randomize(self, ais_string: str) -> str:
        return self.encode(self.decode(ais_string), canonical=False)


def create_ais_codec(
    codec_version: AISCodecVersion = "legacy_v1",
    normalizer: AISNormalizer | None = None,
) -> LegacyAISCodecV1 | MANGOAISCodecV2:
    """Construct a supported AIS codec from serialized configuration."""
    if codec_version == "legacy_v1":
        if normalizer not in (None, "none"):
            raise AISCodecError("Legacy AIS does not support normalization")
        return LegacyAISCodecV1()
    if codec_version in ("mango_v2", "litr_v2"):
        return MANGOAISCodecV2(normalizer or "rdkit_normalizer_v1")
    raise AISCodecError(f"Unsupported AIS codec version: {codec_version}")
