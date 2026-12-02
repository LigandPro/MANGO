"""Unified molecular tokenizer using composition of three layers."""

import json
import pickle
from pathlib import Path

from .modifiers import IdentityModifier, StringModifier
from .representations import MolecularRepresentation
from .strategies import TokenizationStrategy


class MolecularTokenizer:
    """
    Unified tokenizer using composition of:
    - Representation layer: molecule ↔ string conversion
    - Tokenization strategy: string ↔ tokens
    - Modifiers: optional string transformations
    """

    def __init__(
        self,
        representation: MolecularRepresentation,
        tokenization: TokenizationStrategy,
        modifiers: list[StringModifier] | None = None,
        pad_token: str = "[PAD]",
        unk_token: str = "[UNK]",
        bos_token: str = "[BOS]",
        eos_token: str = "[EOS]",
    ):
        """
        Initialize molecular tokenizer.

        Args:
            representation: Molecular representation instance
            tokenization: Tokenization strategy instance
            modifiers: Optional list of string modifiers
            pad_token: Padding token
            unk_token: Unknown token
            bos_token: Beginning of sequence token
            eos_token: End of sequence token
        """
        self.representation = representation
        self.tokenization = tokenization
        self.modifiers = modifiers or [IdentityModifier()]

        # Special tokens
        self.pad_token = pad_token
        self.unk_token = unk_token
        self.bos_token = bos_token
        self.eos_token = eos_token
        self.special_tokens = [pad_token, unk_token, bos_token, eos_token]

        # Vocabulary
        self.token_to_id: dict[str, int] = {}
        self.id_to_token: dict[int, str] = {}
        self.is_trained = False

        self._init_special_tokens()

    def _init_special_tokens(self) -> None:
        """Initialize special tokens in vocabulary."""
        for i, token in enumerate(self.special_tokens):
            self.token_to_id[token] = i
            self.id_to_token[i] = token

    def _apply_modifiers(self, string: str) -> str:
        """
        Apply all modifiers sequentially to string.

        Args:
            string: Input string

        Returns:
            Modified string
        """
        for modifier in self.modifiers:
            string = modifier.modify(string)
        return string

    def tokenize(self, string: str, apply_modifiers: bool = False) -> list[str]:
        """
        Convert string to tokens.

        Args:
            string: Input string (SMILES, SELFIES, or AIS)
            apply_modifiers: Whether to apply modifiers before tokenization

        Returns:
            List of tokens
        """
        # Validate
        if not self.representation.validate(string):
            return [self.unk_token]

        # Apply modifiers (e.g., random SMILES)
        if apply_modifiers:
            string = self._apply_modifiers(string)

        # Tokenize
        tokens = self.tokenization.split(string)
        return tokens if tokens else [self.unk_token]

    def encode(self, string: str, add_special_tokens: bool = True) -> list[int]:
        """
        Convert string to token IDs.

        Args:
            string: Input string
            add_special_tokens: Whether to add BOS/EOS tokens

        Returns:
            List of token IDs
        """
        tokens = self.tokenize(string)
        ids = [self.token_to_id.get(t, self.unk_token_id) for t in tokens]

        if add_special_tokens:
            return [self.bos_token_id] + ids + [self.eos_token_id]
        return ids

    def decode(self, token_ids: list[int], skip_special_tokens: bool = True) -> str:
        """
        Convert token IDs back to string.

        Args:
            token_ids: List of token IDs
            skip_special_tokens: Whether to skip special tokens in output

        Returns:
            Decoded string
        """
        if not self.is_trained:
            raise ValueError("Tokenizer must be trained before decoding")

        tokens = []
        for tid in token_ids:
            if tid in self.id_to_token:
                tokens.append(self.id_to_token[tid])
            else:
                tokens.append(self.unk_token)

        if skip_special_tokens:
            tokens = [t for t in tokens if t not in self.special_tokens]

        # Join tokens using representation-specific joining
        return self.representation.join_tokens(tokens)

    def _validate_strings_parallel(
        self, strings: list[str], n_jobs: int = 1
    ) -> list[str]:
        """
        Validate strings in parallel using joblib.

        Args:
            strings: List of strings to validate
            n_jobs: Number of parallel jobs (-1 for all cores, 1 for sequential)

        Returns:
            List of valid strings
        """
        from joblib import Parallel, delayed
        from tqdm.auto import tqdm

        def _validate_single(s: str) -> str | None:
            """Validate single string."""
            return s if self.representation.validate(s) else None

        # Parallel validation with tqdm progress bar (using return_as='generator')
        results = []
        with tqdm(desc="Validating", total=len(strings), unit="mol") as pbar:
            for result in Parallel(n_jobs=n_jobs, return_as="generator")(
                delayed(_validate_single)(s) for s in strings
            ):
                results.append(result)
                pbar.update(1)

        # Filter out None values (invalid strings)
        return [r for r in results if r is not None]

    def train(self, strings: list[str], n_jobs: int = 1) -> None:
        """
        Build vocabulary from dataset.

        Args:
            strings: List of strings to train on
            n_jobs: Number of parallel jobs for validation (-1 for all cores, 1 for sequential)
        """
        if not strings:
            raise ValueError("Cannot train on empty string list")

        # Filter valid strings (parallel)
        valid_strings = self._validate_strings_parallel(strings, n_jobs=n_jobs)

        if not valid_strings:
            raise ValueError("No valid strings found for training")

        # Train tokenization strategy
        vocab = self.tokenization.train(valid_strings)

        # Add to token mappings (after special tokens)
        next_id = len(self.special_tokens)
        for token in sorted(vocab.keys()):
            if token not in self.token_to_id:
                self.token_to_id[token] = next_id
                self.id_to_token[next_id] = token
                next_id += 1

        self.is_trained = True

    def save_pretrained(self, save_path: str | Path) -> None:
        """
        Save tokenizer configuration and vocabulary.

        Args:
            save_path: Directory to save tokenizer files
        """
        save_path = Path(save_path)
        save_path.mkdir(parents=True, exist_ok=True)

        # Save configuration
        config = {
            "artifact_format_version": 2,
            "representation": self.representation.name,
            "representation_config": self.representation.config,
            "tokenization": self.tokenization.name,
            "tokenization_config": self.tokenization.config,
            "vocab_size": len(self.token_to_id),
            "special_tokens": {
                "pad": self.pad_token,
                "unk": self.unk_token,
                "bos": self.bos_token,
                "eos": self.eos_token,
            },
        }

        with open(save_path / "config.json", "w") as f:
            json.dump(config, f, indent=2)

        # Save vocabulary and tokenization state
        tokenizer_data = {
            "token_to_id": self.token_to_id,
            "id_to_token": self.id_to_token,
            "is_trained": self.is_trained,
            "tokenization_state": {},
        }

        # Save tokenization-specific state (e.g., BPE merges)
        if hasattr(self.tokenization, "bpe_merges"):
            tokenizer_data["tokenization_state"]["bpe_merges"] = [
                list(merge) for merge in self.tokenization.bpe_merges
            ]
            tokenizer_data["tokenization_state"]["merge_frequencies"] = (
                self.tokenization.merge_frequencies
            )
            tokenizer_data["tokenization_state"]["bpe_merge_format_version"] = (
                self.tokenization.bpe_merge_format_version
            )

        with open(save_path / "tokenizer.pkl", "wb") as f:
            pickle.dump(tokenizer_data, f)

    @property
    def vocab_size(self) -> int:
        """Get vocabulary size."""
        return len(self.token_to_id)

    @property
    def pad_token_id(self) -> int:
        """Get PAD token ID."""
        return self.token_to_id[self.pad_token]

    @property
    def unk_token_id(self) -> int:
        """Get UNK token ID."""
        return self.token_to_id[self.unk_token]

    @property
    def bos_token_id(self) -> int:
        """Get BOS token ID."""
        return self.token_to_id[self.bos_token]

    @property
    def eos_token_id(self) -> int:
        """Get EOS token ID."""
        return self.token_to_id[self.eos_token]

    def get_vocab(self) -> dict[str, int]:
        """Get vocabulary dictionary."""
        return self.token_to_id.copy()

    def vocab_size_property(self) -> int:
        """Get actual vocabulary size."""
        return len(self.token_to_id)

    def batch_encode(
        self,
        str_list: list[str],
        max_length: int | None = None,
        padding: bool = True,
        truncation: bool = True,
        add_special_tokens: bool = True,
        return_attention_mask: bool = True,
    ) -> dict[str, list[list[int]]]:
        """
        Batch encode strings with advanced options.

        Args:
            str_list: List of strings to encode
            max_length: Maximum sequence length
            padding: Whether to pad sequences
            truncation: Whether to truncate long sequences
            add_special_tokens: Whether to add BOS/EOS tokens
            return_attention_mask: Whether to return attention masks

        Returns:
            Dictionary with 'input_ids' and optionally 'attention_mask'
        """
        encoded_batch = []

        for string in str_list:
            token_ids = self.encode(string, add_special_tokens=add_special_tokens)
            encoded_batch.append(token_ids)

        # Determine max length
        if max_length is None:
            max_length = max(len(seq) for seq in encoded_batch) if encoded_batch else 0

        # Apply truncation and padding
        input_ids = []
        attention_mask = [] if return_attention_mask else None

        for token_ids in encoded_batch:
            # Truncation
            if truncation and len(token_ids) > max_length:
                token_ids = token_ids[:max_length]
                if (
                    add_special_tokens
                    and len(token_ids) > 0
                    and token_ids[-1] != self.eos_token_id
                ):
                    token_ids[-1] = self.eos_token_id

            # Padding
            original_length = len(token_ids)
            if padding and len(token_ids) < max_length:
                pad_length = max_length - len(token_ids)
                token_ids.extend([self.pad_token_id] * pad_length)

            input_ids.append(token_ids)

            if return_attention_mask:
                mask = [1] * original_length + [0] * (len(token_ids) - original_length)
                attention_mask.append(mask)

        result = {"input_ids": input_ids}
        if return_attention_mask:
            result["attention_mask"] = attention_mask
        return result

    def batch_decode(
        self, batch_token_ids: list[list[int]], skip_special_tokens: bool = True
    ) -> list[str]:
        """
        Batch decode token IDs back to strings.

        Args:
            batch_token_ids: List of token ID lists
            skip_special_tokens: Whether to skip special tokens

        Returns:
            List of decoded strings
        """
        return [
            self.decode(token_ids, skip_special_tokens=skip_special_tokens)
            for token_ids in batch_token_ids
        ]
