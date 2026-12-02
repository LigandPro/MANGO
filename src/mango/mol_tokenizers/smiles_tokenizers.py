import warnings
from typing import Literal

from .tokenizer import MolecularTokenizer


class AtomWiseTokenizer(MolecularTokenizer):
    def __init__(
        self,
        pad_token: str = "[PAD]",
        unk_token: str = "[UNK]",
        bos_token: str = "[BOS]",
        eos_token: str = "[EOS]",
        verbose: Literal[0, 1] = 1,
    ) -> None:
        warnings.warn(
            "AtomWiseTokenizer is deprecated. Use TokenizerFactory.create("
            "representation='smiles', tokenization='atomwise') instead. "
            "This class will be removed in a future version.",
            DeprecationWarning,
            stacklevel=2,
        )

        # Import here to avoid circular imports
        from .representations import SMILESRepresentation
        from .strategies import AtomWiseTokenization

        # Initialize using composition
        super().__init__(
            representation=SMILESRepresentation(),
            tokenization=AtomWiseTokenization(),
            modifiers=[],
            pad_token=pad_token,
            unk_token=unk_token,
            bos_token=bos_token,
            eos_token=eos_token,
        )
        self.verbose = verbose

    # Legacy methods retained for backward compatibility
    def _validate_smiles(self, smiles: str):
        """Legacy method - delegates to representation.validate()."""
        return self.representation.validate(smiles)

    def _split(self, smiles: str) -> list[str]:
        """Legacy method - delegates to tokenization.split()."""
        return self.tokenization.split(smiles)
