"""Factory for creating tokenizers from configuration."""

import json
import pickle
from pathlib import Path
from typing import Literal

from .modifiers import IdentityModifier, RandomSmilesModifier, StringModifier
from .representations import (
    AtomInSmilesRepresentation,
    DeepSmilesRepresentation,
    MolecularRepresentation,
    SafeRepresentation,
    SELFIESRepresentation,
    SMILESRepresentation,
)
from .strategies import (
    AtomWiseTokenization,
    BPETokenization,
    CharacterTokenization,
    TokenizationStrategy,
)
from .tokenizer import MolecularTokenizer

RepresentationType = Literal[
    "smiles", "selfies", "atom_in_smiles", "deepsmiles", "safe"
]
TokenizationType = Literal["atomwise", "bpe", "character"]


class TokenizerFactory:
    """Factory for config-driven tokenizer creation."""

    _repr_registry: dict[str, type[MolecularRepresentation]] = {
        "smiles": SMILESRepresentation,
        "selfies": SELFIESRepresentation,
        "atom_in_smiles": AtomInSmilesRepresentation,
        "deepsmiles": DeepSmilesRepresentation,
        "safe": SafeRepresentation,
    }

    _tokenization_registry: dict[str, type[TokenizationStrategy]] = {
        "atomwise": AtomWiseTokenization,
        "bpe": BPETokenization,
        "character": CharacterTokenization,
    }

    @classmethod
    def create(
        cls,
        representation: RepresentationType,
        tokenization: TokenizationType,
        modifiers_config: list[dict] | None = None,
        pad_token: str = "[PAD]",
        unk_token: str = "[UNK]",
        bos_token: str = "[BOS]",
        eos_token: str = "[EOS]",
        representation_kwargs: dict | None = None,
        **tokenization_kwargs,
    ) -> MolecularTokenizer:
        """
        Create a tokenizer with specified representation and tokenization.

        Args:
            representation: Representation type ('smiles', 'selfies', 'atom_in_smiles')
            tokenization: Tokenization strategy ('atomwise', 'bpe', 'character')
            modifiers_config: List of modifier configurations
            pad_token: Padding token
            unk_token: Unknown token
            bos_token: Beginning of sequence token
            eos_token: End of sequence token
            **tokenization_kwargs: Additional kwargs for tokenization strategy (e.g., vocab_size)

        Returns:
            Configured MolecularTokenizer instance

        Example:
            tokenizer = TokenizerFactory.create(
                representation="smiles",
                tokenization="bpe",
                vocab_size=5000,  # passed to BPETokenization
                min_frequency=10,
                pad_token="[PAD]",
                modifiers_config=[{"type": "random_smiles", "prob": 0.5}]
            )
        """
        # Create representation
        repr_class = cls._repr_registry.get(representation)
        if repr_class is None:
            raise ValueError(
                f"Unknown representation: {representation}. "
                f"Available: {list(cls._repr_registry.keys())}"
            )
        repr_instance = repr_class(**(representation_kwargs or {}))

        # Create tokenization strategy
        tokenization_class = cls._tokenization_registry.get(tokenization)
        if tokenization_class is None:
            raise ValueError(
                f"Unknown tokenization: {tokenization}. "
                f"Available: {list(cls._tokenization_registry.keys())}"
            )

        # All tokenization strategies now accept representation_name
        tokenization_instance = tokenization_class(
            representation_name=representation, **tokenization_kwargs
        )

        # Create modifiers
        modifiers = cls._create_modifiers(modifiers_config, repr_instance)

        return MolecularTokenizer(
            representation=repr_instance,
            tokenization=tokenization_instance,
            modifiers=modifiers,
            pad_token=pad_token,
            unk_token=unk_token,
            bos_token=bos_token,
            eos_token=eos_token,
        )

    @classmethod
    def _create_modifiers(
        cls,
        modifiers_config: list[dict] | None,
        representation: MolecularRepresentation | None = None,
    ) -> list[StringModifier]:
        """
        Create modifier instances from configuration.

        Args:
            modifiers_config: List of modifier configurations

        Returns:
            List of StringModifier instances
        """
        if not modifiers_config:
            return [IdentityModifier()]

        modifiers = []
        for cfg in modifiers_config:
            modifier_type = cfg.get("type")

            if modifier_type == "random_smiles":
                prob = cfg.get("prob", 1.0)
                modifiers.append(RandomSmilesModifier(prob=prob))
            elif modifier_type == "random_selfies":
                prob = cfg.get("prob", 1.0)
                from mango.mol_tokenizers.modifiers import RandomSELFIESModifier

                modifiers.append(RandomSELFIESModifier(prob=prob))
            elif modifier_type == "random_ais":
                prob = cfg.get("prob", 1.0)
                from mango.mol_tokenizers.modifiers import RandomAISModifier

                modifiers.append(
                    RandomAISModifier(prob=prob, representation=representation)
                )
            elif modifier_type == "random_deepsmiles":
                prob = cfg.get("prob", 1.0)
                from mango.mol_tokenizers.modifiers import RandomDeepSmilesModifier

                modifiers.append(RandomDeepSmilesModifier(prob=prob))
            elif modifier_type == "random_safe":
                prob = cfg.get("prob", 1.0)
                from mango.mol_tokenizers.modifiers import RandomSafeModifier

                modifiers.append(RandomSafeModifier(prob=prob))
            elif modifier_type == "identity":
                modifiers.append(IdentityModifier())
            else:
                raise ValueError(f"Unknown modifier type: {modifier_type}")

        return modifiers if modifiers else [IdentityModifier()]

    @classmethod
    def from_pretrained(
        cls,
        path: str | Path,
        modifiers_config: list[dict] | None = None,
    ) -> MolecularTokenizer:
        """
        Load a trained tokenizer from disk.

        Args:
            path: Directory containing tokenizer files
            modifiers_config: Optional modifier configurations to apply

        Returns:
            Loaded MolecularTokenizer instance

        Raises:
            FileNotFoundError: If tokenizer files not found
            ValueError: If configuration is invalid
        """
        path = Path(path)

        # Load configuration
        config_path = path / "config.json"
        if not config_path.exists():
            raise FileNotFoundError(f"Config file not found: {config_path}")

        with open(config_path) as f:
            config = json.load(f)

        # Validate required fields
        if "representation" not in config:
            raise ValueError(
                "Tokenizer config missing 'representation' field. "
                "This tokenizer was created with an old version. "
                "Please retrain the tokenizer with the current architecture."
            )
        if "tokenization" not in config:
            raise ValueError(
                "Tokenizer config missing 'tokenization' field. "
                "This tokenizer was created with an old version. "
                "Please retrain the tokenizer with the current architecture."
            )

        # Create base tokenizer with same representation and tokenization
        representation_kwargs = cls._representation_kwargs_from_config(config)
        tokenization_kwargs = cls._tokenization_kwargs_from_config(config)
        special_tokens = config.get("special_tokens") or {}
        tokenizer = cls.create(
            representation=config["representation"],
            tokenization=config["tokenization"],
            modifiers_config=modifiers_config,
            pad_token=special_tokens.get("pad", "[PAD]"),
            unk_token=special_tokens.get("unk", "[UNK]"),
            bos_token=special_tokens.get("bos", "[BOS]"),
            eos_token=special_tokens.get("eos", "[EOS]"),
            representation_kwargs=representation_kwargs,
            **tokenization_kwargs,
        )

        # Load vocabulary
        pkl_path = path / "tokenizer.pkl"
        if not pkl_path.exists():
            raise FileNotFoundError(f"Tokenizer data not found: {pkl_path}")

        with open(pkl_path, "rb") as f:
            data = pickle.load(f)

        tokenizer.token_to_id = data["token_to_id"]
        tokenizer.id_to_token = {int(k): v for k, v in data["id_to_token"].items()}
        tokenizer.is_trained = data.get("is_trained", True)

        # Restore tokenization-specific state (e.g., BPE merges)
        if "tokenization_state" in data:
            state = data["tokenization_state"]

            if "bpe_merges" in state:
                tokenizer.tokenization.bpe_merges = [
                    tuple(merge) for merge in state["bpe_merges"]
                ]
                tokenizer.tokenization.merge_frequencies = state.get(
                    "merge_frequencies", []
                )
                tokenizer.tokenization.bpe_merge_format_version = state.get(
                    "bpe_merge_format_version",
                    config.get("tokenization_config", {}).get(
                        "bpe_merge_format_version", 1
                    ),
                )

        return tokenizer

    @staticmethod
    def _representation_kwargs_from_config(config: dict) -> dict:
        """Translate serialized representation metadata into constructor kwargs."""
        if config.get("representation") != "atom_in_smiles":
            return {}
        representation_config = config.get("representation_config")
        if representation_config is None:
            return {"codec_version": "legacy_v1", "normalizer": "none"}
        codec = representation_config.get("codec")
        codec_version = representation_config.get("codec_version")
        if codec in ("mango_ais", "litr_ais") and codec_version == 2:
            return {
                "codec_version": "mango_v2",
                "normalizer": representation_config.get(
                    "normalizer", "rdkit_normalizer_v1"
                ),
            }
        if codec == "external_atominsmiles" and codec_version == 1:
            return {"codec_version": "legacy_v1", "normalizer": "none"}
        raise ValueError(
            f"Unsupported Atom-in-SMILES representation configuration: "
            f"{representation_config}"
        )

    @staticmethod
    def _tokenization_kwargs_from_config(config: dict) -> dict:
        """Restore BPE construction parameters when artifact metadata provides them."""
        if config.get("tokenization") != "bpe":
            return {}
        tokenization_config = config.get("tokenization_config", {})
        return {
            key: tokenization_config[key]
            for key in ("vocab_size", "min_frequency")
            if key in tokenization_config
        }

    @classmethod
    def register_representation(
        cls, name: str, repr_class: type[MolecularRepresentation]
    ) -> None:
        """
        Register a new representation type.

        Args:
            name: Representation name identifier
            repr_class: MolecularRepresentation subclass
        """
        cls._repr_registry[name] = repr_class

    @classmethod
    def register_tokenization(
        cls, name: str, tokenization_class: type[TokenizationStrategy]
    ) -> None:
        """
        Register a new tokenization strategy.

        Args:
            name: Tokenization name identifier
            tokenization_class: TokenizationStrategy subclass
        """
        cls._tokenization_registry[name] = tokenization_class

    @classmethod
    def list_representations(cls) -> list[str]:
        """
        Get list of available representations.

        Returns:
            List of representation names
        """
        return list(cls._repr_registry.keys())

    @classmethod
    def list_tokenizations(cls) -> list[str]:
        """
        Get list of available tokenization strategies.

        Returns:
            List of tokenization names
        """
        return list(cls._tokenization_registry.keys())
