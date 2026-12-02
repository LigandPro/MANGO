"""Fit a molecular tokenizer from prepared training strings."""

import argparse
import logging
from dataclasses import dataclass, field
from pathlib import Path

from mango.mol_tokenizers.factory import TokenizerFactory
from omegaconf import OmegaConf
from tqdm.auto import tqdm

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


@dataclass
class PathsConfig:
    """Input/output paths configuration."""

    input: str
    output: str


@dataclass
class TokenizerConfig:
    """Tokenizer architecture configuration."""

    representation: str = "smiles"
    tokenization: str = "atomwise"
    source_format: str = "smiles"
    convert_to_representation: bool = True


@dataclass
class TokenizationKwargs:
    """Tokenization strategy parameters."""

    vocab_size: int = 5000
    min_frequency: int = 10
    verbose: bool = True


@dataclass
class TrainingConfig:
    """Training parameters configuration."""

    max_mols: int | None = None
    max_warnings: int = 10
    n_jobs: int = 1  # Number of parallel jobs (-1 for all cores)


@dataclass
class SpecialTokensConfig:
    """Special tokens configuration."""

    pad_token: str = "[PAD]"
    unk_token: str = "[UNK]"
    bos_token: str = "[BOS]"
    eos_token: str = "[EOS]"


@dataclass
class TokenizerTrainingConfig:
    """Complete tokenizer training configuration."""

    paths: PathsConfig
    tokenizer: TokenizerConfig
    representation_kwargs: dict = field(default_factory=dict)
    tokenization_kwargs: TokenizationKwargs = field(default_factory=TokenizationKwargs)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    special_tokens: SpecialTokensConfig = field(default_factory=SpecialTokensConfig)


def load_config(config_path: str) -> TokenizerTrainingConfig:
    """
    Load configuration from YAML file.

    Args:
        config_path: Path to configuration file

    Returns:
        Loaded configuration
    """
    cfg = OmegaConf.load(config_path)

    # Convert to structured config
    schema = OmegaConf.structured(TokenizerTrainingConfig)
    cfg = OmegaConf.merge(schema, cfg)

    return OmegaConf.to_object(cfg)


def _convert_single(string: str, representation) -> tuple[str | None, str | None]:
    """
    Convert single SMILES string to target representation (for parallel processing).

    Args:
        string: SMILES string to convert
        representation: MolecularRepresentation instance

    Returns:
        Tuple of (converted_string, error_message)
    """
    try:
        converted = representation.convert_from_smiles(string)
        return (converted, None)
    except Exception as e:
        return (None, str(e))


def parallel_convert_from_smiles(
    strings: list[str],
    representation,
    n_jobs: int = 1,
    max_warnings: int = 10,
) -> tuple[list[str], int]:
    """
    Convert SMILES strings to target representation in parallel.

    Args:
        strings: List of SMILES strings to convert
        representation: MolecularRepresentation instance
        n_jobs: Number of parallel jobs (-1 for all cores, 1 for sequential)
        max_warnings: Maximum number of warnings to display

    Returns:
        Tuple of (converted_strings, failed_count)
    """
    from joblib import Parallel, delayed

    logger.info(f"Converting {len(strings):,} strings using {n_jobs} job(s)...")

    # Parallel conversion with tqdm progress bar (using return_as='generator')
    results = []
    with tqdm(desc="Converting", total=len(strings), unit="mol") as pbar:
        for result in Parallel(n_jobs=n_jobs, return_as="generator")(
            delayed(_convert_single)(s, representation) for s in strings
        ):
            results.append(result)
            pbar.update(1)

    # Process results
    converted_strings = []
    failed = 0
    for result, error in results:
        if result is not None:
            converted_strings.append(result)
        else:
            failed += 1
            if failed <= max_warnings:
                logger.warning(f"Conversion failed: {error}")

    return converted_strings, failed


def train_tokenizer(config: TokenizerTrainingConfig) -> None:
    """
    Train a molecular tokenizer from configuration.

    Args:
        config: Tokenizer training configuration
    """
    # Load input data
    input_path = Path(config.paths.input)
    logger.info(f"Loading data from {input_path}")

    with open(input_path) as f:
        strings = [line.strip() for line in f if line.strip()]

    # Apply max_mols limit if specified
    if config.training.max_mols is not None:
        strings = strings[: config.training.max_mols]
        logger.info(f"Limited to {config.training.max_mols:,} molecules")

    logger.info(f"Loaded {len(strings):,} strings")

    # Create tokenizer
    logger.info(
        f"Creating tokenizer: {config.tokenizer.representation} + "
        f"{config.tokenizer.tokenization}"
    )

    # Prepare tokenization kwargs based on strategy
    tokenization_kwargs = {}
    if config.tokenizer.tokenization == "bpe":
        tokenization_kwargs = {
            "vocab_size": config.tokenization_kwargs.vocab_size,
            "min_frequency": config.tokenization_kwargs.min_frequency,
            "verbose": config.tokenization_kwargs.verbose,
        }

    tokenizer = TokenizerFactory.create(
        representation=config.tokenizer.representation,
        tokenization=config.tokenizer.tokenization,
        representation_kwargs=config.representation_kwargs,
        pad_token=config.special_tokens.pad_token,
        unk_token=config.special_tokens.unk_token,
        bos_token=config.special_tokens.bos_token,
        eos_token=config.special_tokens.eos_token,
        **tokenization_kwargs,
    )

    # Convert to target representation if needed
    training_data = strings
    if (
        config.tokenizer.convert_to_representation
        and config.tokenizer.source_format == "smiles"
        and config.tokenizer.representation != "smiles"
    ):
        logger.info(
            f"Converting from {config.tokenizer.source_format} to "
            f"{config.tokenizer.representation}..."
        )

        # Use parallel conversion
        converted_strings, failed = parallel_convert_from_smiles(
            strings,
            tokenizer.representation,
            n_jobs=config.training.n_jobs,
            max_warnings=config.training.max_warnings,
        )

        logger.info(f"Converted {len(converted_strings):,} strings ({failed} failed)")
        training_data = converted_strings

    # Train tokenizer
    logger.info("Training tokenizer...")
    tokenizer.train(training_data, n_jobs=config.training.n_jobs)

    # Save tokenizer
    output_path = Path(config.paths.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    logger.info(f"Saving tokenizer to {output_path}")
    tokenizer.save_pretrained(output_path)

    # Log summary
    logger.info("=" * 60)
    logger.info("Tokenizer training completed successfully!")
    logger.info(f"Vocabulary size: {tokenizer.vocab_size}")
    logger.info(f"Representation: {tokenizer.representation.name}")
    logger.info(f"Tokenization: {tokenizer.tokenization.name}")
    logger.info(f"Output location: {output_path}")
    logger.info("=" * 60)


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Train a molecular tokenizer from configuration file"
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to tokenizer training configuration file (YAML)",
    )

    args = parser.parse_args()

    # Load configuration
    logger.info(f"Loading configuration from {args.config}")
    config = load_config(args.config)

    # Train tokenizer
    train_tokenizer(config)


if __name__ == "__main__":
    main()
