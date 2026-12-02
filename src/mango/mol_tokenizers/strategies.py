"""Tokenization strategy layer: string ↔ tokens conversion."""

from abc import ABC, abstractmethod
from collections import Counter
from time import time

from tqdm.auto import tqdm


class TokenizationStrategy(ABC):
    """Base class for tokenization methods."""

    @abstractmethod
    def split(self, string: str) -> list[str]:
        """
        Split string into tokens.

        Args:
            string: Input string to tokenize

        Returns:
            List of tokens
        """

    @abstractmethod
    def train(self, strings: list[str]) -> dict[str, int]:
        """
        Build vocabulary from strings.

        Args:
            strings: List of strings to train on

        Returns:
            Dictionary mapping token to arbitrary ID (for frequency tracking)
        """

    @property
    @abstractmethod
    def name(self) -> str:
        """
        Get strategy name.

        Returns:
            Name identifier (e.g., 'atomwise', 'bpe', 'character')
        """

    @property
    def config(self) -> dict:
        """Serializable tokenization-specific configuration."""
        return {}


class AtomWiseTokenization(TokenizationStrategy):
    """Tokenize by chemical atoms (representation-aware)."""

    def __init__(self, representation_name: str = "smiles"):
        """
        Initialize atom-wise tokenization.

        Args:
            representation_name: Name of the representation ('smiles', 'selfies', 'atom_in_smiles', 'safe')
        """
        self.representation_name = representation_name

        if representation_name in ("smiles", "deepsmiles", "safe"):
            from .regexp import SMILES_TOKENS_REGEX

            self.regex = SMILES_TOKENS_REGEX
        else:
            self.regex = None

    def split(self, string: str) -> list[str]:
        """
        Split string using representation-specific atom-level splitting.

        Args:
            string: Molecular string (SMILES, SELFIES, or AIS)

        Returns:
            List of atom-level tokens
        """
        if self.representation_name in ("smiles", "deepsmiles", "safe"):
            # Use regex for SMILES, DeepSMILES, or SAFE (SAFE strings are valid SMILES)
            return self.regex.findall(string)

        if self.representation_name == "selfies":
            # Use SELFIES split function
            import selfies as sf

            return list(sf.split_selfies(string))

        if self.representation_name == "atom_in_smiles":
            # AIS tokens are space-separated
            return string.split()

        raise ValueError(f"Unknown representation: {self.representation_name}")

    def train(self, strings: list[str]) -> dict[str, int]:
        """
        Build vocabulary by collecting all unique tokens.

        Args:
            strings: List of molecular strings

        Returns:
            Dictionary mapping token to frequency count
        """
        token_counts = Counter()
        for string in strings:
            tokens = self.split(string)
            token_counts.update(tokens)

        return dict(token_counts)

    @property
    def name(self) -> str:
        return "atomwise"


class BPETokenization(TokenizationStrategy):
    """Byte-Pair Encoding tokenization (representation-aware)."""

    def __init__(
        self,
        representation_name: str = "smiles",
        vocab_size: int = 1000,
        min_frequency: int = 2,
        verbose: bool = False,
    ):
        """
        Initialize BPE tokenizer.

        Args:
            representation_name: Name of the representation ('smiles', 'selfies', 'atom_in_smiles')
            vocab_size: Maximum vocabulary size
            min_frequency: Minimum frequency for BPE merges
            verbose: Enable progress bars
        """
        self.representation_name = representation_name
        self.vocab_size = vocab_size
        self.min_frequency = min_frequency
        self.verbose = verbose
        self.bpe_merge_format_version = 2
        self.bpe_merges: list[tuple[str, str]] = []
        self.merge_frequencies: list[int] = []

        # Store regex for atom-wise splitting of SMILES/DeepSMILES/SAFE
        if representation_name in ("smiles", "deepsmiles", "safe"):
            from .regexp import SMILES_TOKENS_REGEX

            self.regex = SMILES_TOKENS_REGEX
        else:
            self.regex = None

    def _join_pair(self, pair: tuple[str, str]) -> str:
        """
        Join a pair of tokens into a single merged token.

        For AIS: tokens must be space-separated
        For others: tokens are directly concatenated

        Args:
            pair: Tuple of two tokens to merge

        Returns:
            Merged token string
        """
        if self.representation_name == "atom_in_smiles":
            return " ".join(pair)  # Space-separated for AIS
        return "".join(pair)  # Direct concatenation for SMILES/SELFIES

    def _initial_split(self, string: str) -> list[str]:
        """
        Perform initial split based on representation.

        For SMILES/DeepSMILES: Use atom-wise regex (handles Cl, Br, [NH3+], %10, etc.)
        For SELFIES: Use SELFIES symbol splitting
        For AIS: Use space-separated splitting

        Args:
            string: Input string (SMILES, SELFIES, or AIS)

        Returns:
            Initial token list (atom-level, not character-level)
        """
        if self.representation_name in ("smiles", "deepsmiles", "safe"):
            # Atom-wise splitting using regex (NOT character-level!)
            # This ensures Cl, Br, [NH3+], %10 are single tokens. SAFE strings are valid SMILES.
            return self.regex.findall(string)

        if self.representation_name == "selfies":
            # Symbol-level for SELFIES
            import selfies as sf

            return list(sf.split_selfies(string))

        if self.representation_name == "atom_in_smiles":
            # Space-separated for AIS
            return string.split()

        # Fallback: character-level (should not be reached)
        return list(string)

    def split(self, string: str) -> list[str]:
        """
        Split string using learned BPE merges.

        Args:
            string: Input string

        Returns:
            List of BPE tokens
        """
        symbols = self._initial_split(string)

        # Apply learned merges in order
        for pair in self.bpe_merges:
            new_symbols = []
            i = 0
            while i < len(symbols):
                if (
                    i < len(symbols) - 1
                    and symbols[i] == pair[0]
                    and symbols[i + 1] == pair[1]
                ):
                    new_symbols.append(self._join_pair(pair))
                    i += 2
                else:
                    new_symbols.append(symbols[i])
                    i += 1
            symbols = new_symbols

        return symbols

    def train(self, strings: list[str]) -> dict[str, int]:
        """
        Train BPE tokenizer on strings.

        Uses HuggingFace ``tokenizers`` Rust backend for ~17x speedup.
        Each atom-level token is mapped to a unique Unicode character so that
        HF's character-level BPE operates at the atom-token granularity.
        Learned merges are mapped back to atom tokens for inference.

        Args:
            strings: List of strings to train on

        Returns:
            Final vocabulary with token frequencies
        """
        if not strings:
            raise ValueError("Cannot train on empty string list")

        start_time = time()

        import json

        from tokenizers import Tokenizer
        from tokenizers.models import BPE
        from tokenizers.trainers import BpeTrainer

        # Step 1: Pre-tokenize all strings and collect unique atom tokens
        atom_set: set[str] = set()
        split_cache: list[list[str]] = []
        iterator = tqdm(strings, desc="Pre-tokenizing", disable=not self.verbose)
        for s in iterator:
            tokens = self._initial_split(s)
            split_cache.append(tokens)
            atom_set.update(tokens)

        if not atom_set:
            raise ValueError("No valid strings found for training")

        initial_vocab_size = len(atom_set)

        # Step 2: Map each atom token to a unique Unicode character (CJK block)
        sorted_atoms = sorted(atom_set)
        _BASE = 0x4E00
        atom_to_char: dict[str, str] = {}
        char_to_atom: dict[str, str] = {}
        for i, atom in enumerate(sorted_atoms):
            c = chr(_BASE + i)
            atom_to_char[atom] = c
            char_to_atom[c] = atom

        # Step 3: Encode all strings as Unicode character sequences
        encoded: list[str] = []
        for tokens in split_cache:
            if tokens:
                encoded.append("".join(atom_to_char[t] for t in tokens))

        # Step 4: Train HF BPE (character-level on mapped chars = atom-level)
        tokenizer = Tokenizer(BPE(unk_token=chr(_BASE + len(sorted_atoms))))

        trainer = BpeTrainer(
            vocab_size=self.vocab_size - 4,  # reserve special tokens
            min_frequency=self.min_frequency,
            show_progress=self.verbose,
            initial_alphabet=list(atom_to_char.values()),
            special_tokens=[],
        )

        tokenizer.train_from_iterator(encoded, trainer=trainer)

        # Step 5: Extract merges and map back to atom tokens
        model_json = json.loads(tokenizer.to_str())
        hf_merges = model_json.get("model", {}).get("merges", [])

        def _decode_hf_token(tok: str) -> str:
            separator = " " if self.representation_name == "atom_in_smiles" else ""
            return separator.join(char_to_atom.get(c, c) for c in tok)

        self.bpe_merges = []
        self.merge_frequencies = []
        for merge_entry in hf_merges:
            if isinstance(merge_entry, str):
                parts = merge_entry.split(" ", 1)
            elif isinstance(merge_entry, (list, tuple)):
                parts = list(merge_entry)
            else:
                continue
            if len(parts) == 2:
                self.bpe_merges.append(
                    (_decode_hf_token(parts[0]), _decode_hf_token(parts[1]))
                )
                self.merge_frequencies.append(0)

        # Build vocabulary
        vocab: set[str] = set(atom_set)
        for pair in self.bpe_merges:
            vocab.add(self._join_pair(pair))

        training_time = time() - start_time

        if self.verbose:
            print(f"\n✓ BPE training completed in {training_time:.2f}s")
            print(f"  Initial vocabulary: {initial_vocab_size} symbols")
            print(f"  Final vocabulary:   {len(vocab)} symbols")
            print(f"  BPE merges:         {len(self.bpe_merges)}")

        # Return vocabulary with dummy frequencies
        return {token: i for i, token in enumerate(sorted(vocab))}

    @property
    def name(self) -> str:
        return "bpe"

    @property
    def config(self) -> dict:
        """Return BPE training and merge-format metadata."""
        return {
            "vocab_size": self.vocab_size,
            "min_frequency": self.min_frequency,
            "bpe_merge_format_version": self.bpe_merge_format_version,
        }


class CharacterTokenization(TokenizationStrategy):
    """Character-level tokenization (representation-aware fallback)."""

    def __init__(self, representation_name: str = "smiles"):
        """
        Initialize character-level tokenization.

        Args:
            representation_name: Name of the representation
        """
        self.representation_name = representation_name

    def split(self, string: str) -> list[str]:
        """
        Split string based on representation.

        For most representations: character-level
        For AIS: space-separated (since AIS tokens contain many characters)

        Args:
            string: Input string

        Returns:
            List of tokens/characters
        """
        if self.representation_name == "atom_in_smiles":
            # AIS: split by spaces (tokens are multi-character)
            return string.split()
        # SMILES/SELFIES: character-level
        return list(string)

    def train(self, strings: list[str]) -> dict[str, int]:
        """
        Build vocabulary using representation-aware splitting.

        Args:
            strings: List of strings

        Returns:
            Dictionary mapping token/character to frequency
        """
        token_counts = Counter()
        for string in strings:
            tokens = self.split(string)
            token_counts.update(tokens)

        return dict(token_counts)

    @property
    def name(self) -> str:
        return "character"
