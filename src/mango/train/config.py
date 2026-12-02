"""Configuration management for Modded GPT training using OmegaConf."""

from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from omegaconf import DictConfig, OmegaConf

logger = logging.getLogger(__name__)


@dataclass
class ModelConfig:
    """Model architecture configuration.

    Note: vocab_size is optional and will be automatically set from the tokenizer
    during training if not specified.

    Sequence length is controlled solely by ``data.max_length``. Legacy
    ``model.max_seq_len`` in YAML is accepted only as a removed-key migration
    check (must match ``data.max_length``) and is never stored on the object.
    """

    vocab_size: int | None = None  # Auto-detected from tokenizer
    num_heads: int = 6
    head_dim: int = 128
    model_dim: int = 768
    use_fp8: bool = False
    compile: bool = False  # wrap GPT with torch.compile
    # Compilation mode passed to torch.compile.  "default" is safe with dynamic
    # padding (variable sequence lengths).  "reduce-overhead" uses CUDA graphs
    # and requires static shapes — do NOT use with dynamic padding enabled.
    compile_mode: str = "default"
    # ~33% extra compute per block in exchange for ~50% activation memory reduction,
    # enabling 2-4x larger per-GPU batch sizes.
    gradient_checkpointing: bool = False


@dataclass
class OptimizerConfig:
    """Optimizer configuration.

    ``weight_decay`` is a deprecated alias for ``muon_weight_decay``.
    AdamW uses ``adam_weight_decay`` (default 0.0); Muon uses
    ``muon_weight_decay``.
    """

    learning_rate: float = 0.008
    muon_learning_rate: float = 0.03
    adam_lm_head_lr_multiplier: float = 1.0
    adam_scalar_lr_multiplier: float = 5.0
    adam_embedding_lr_multiplier: float = 75.0
    adam_weight_decay: float = 0.0
    muon_weight_decay: float = 0.01
    weight_decay: float | None = None  # Deprecated alias for muon_weight_decay
    betas: tuple = (0.65, 0.95)
    adam_eps: float = 1e-8


@dataclass
class SchedulerConfig:
    """Learning rate and momentum scheduler configuration."""

    max_steps: int | str = 10000
    cooldown_frac: float = 0.5
    post_cooldown_steps: int = 0
    muon_warmup_steps: int | None = 300
    muon_cooldown_steps: int | None = 50
    post_cooldown_frac: float | None = None
    muon_warmup_frac: float | None = None
    muon_cooldown_frac: float | None = None
    momentum_min: float = 0.85
    momentum_max: float = 0.95


@dataclass
class DataConfig:
    """Data configuration."""

    train_data: str = "data/train.smi"
    val_data: str = "data/validation.smi"
    tokenizer_path: str = "artifacts/tokenizer"

    # Optional assertions against the loaded tokenizer artifact
    representation: str = "smiles"  # 'smiles', 'selfies', 'atom_in_smiles'
    tokenization: str = "atomwise"  # 'atomwise', 'bpe', 'character'

    # Source data format (for automatic conversion)
    source_format: str = "smiles"  # Format of data in train_data/val_data files

    # Modifiers for augmentation
    modifiers: list[dict] = field(default_factory=list)

    max_length: int = 512
    batch_size: int = 32
    num_workers: int = 4

    # Chunk size for ChunkShuffleSampler (replaces shuffle=True to avoid
    # O(N) torch.randperm allocation at each epoch). Set to -1 to shuffle the
    # complete dataset, which restores O(N) sampler memory use.
    shuffle_chunk_size: int = 10_000

    # Number of batches pre-fetched per DataLoader worker. Must be None when
    # num_workers=0 (PyTorch raises if prefetch_factor is set with no workers).
    prefetch_factor: int | None = 4

    # Pre-tokenized binary cache (P1-A). When set, training uses
    # PreTokenizedDataset instead of on-the-fly tokenization.
    pretokenized_path: str | None = None
    pretokenized_k_enumerations: int = 1


@dataclass
class TrainingConfig:
    """Training configuration."""

    # Final artifacts (config, checkpoints, logs) are written under
    # <output_dir>/<experiment_name>/. experiment_name also doubles as the
    output_dir: str = "outputs"
    experiment_name: str = ""
    num_epochs: int = 10
    global_batch_size: int | None = None
    num_nodes: int = 1
    accelerator: str = "gpu"
    devices: int = 1
    strategy: str = "auto"
    # Process-group collective timeout (minutes). Must exceed the worst-case
    # rank-0-only work (sampling callback: reference-set build + FCD/MolScore),
    # otherwise non-active ranks time out at the post-sampling barrier.
    ddp_timeout_minutes: int = 120
    precision: str = "bf16-mixed"
    gradient_clip_val: float = 1.0
    log_every_n_steps: int = 10
    val_check_interval: int | float | None = None

    # Checkpoint settings: only best and last checkpoints are retained
    # using Lightning ModelCheckpoint.
    save_checkpoint: bool = True

    # Resume from a Lightning checkpoint. Legacy checkpoints without
    # mango_training_state require legacy_optimizer_update_step or
    # weights_only_resume.
    resume_ckpt: str | None = None
    legacy_optimizer_update_step: int | None = None
    weights_only_resume: bool = False
    # When True with weights_only_resume, allow missing/unexpected keys and
    # log them. Default False requires an exact state_dict match.
    allow_partial_weights: bool = False

    # Filled after runtime resolution; written to config.resolved.yaml.
    resolved_accumulate_grad_batches: int | None = None

    # Early stopping
    early_stopping: bool = True
    early_stopping_patience: int = 5


@dataclass
class Config:
    """Complete training configuration."""

    model: ModelConfig = field(default_factory=ModelConfig)
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)
    data: DataConfig = field(default_factory=DataConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)

    # Random seed
    seed: int | None = None

    def to_dict(self) -> dict:
        """
        Convert configuration to dictionary for logging.

        Deprecated aliases (``model.max_seq_len``, ``optimizer.weight_decay``)
        are stripped so logged configs match runtime behavior.
        """
        cfg = OmegaConf.structured(self)
        return OmegaConf.to_container(_sanitize_config_node(cfg), resolve=True)


def _collect_leaf_keys(cfg: DictConfig, prefix: str = "") -> set[str]:
    """Collect dotted leaf keys present in a DictConfig."""
    keys: set[str] = set()
    for key, value in cfg.items():
        dotted = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(value, DictConfig):
            keys |= _collect_leaf_keys(value, dotted)
        else:
            keys.add(dotted)
    return keys


def _normalize_and_validate_config(
    cfg: DictConfig,
    provided_keys: set[str],
    removed_values: dict[str, Any] | None = None,
) -> None:
    """Normalize deprecated fields and validate config invariants in-place."""
    removed_values = removed_values or {}

    # Scheduler mode and phase validation. Fixed-step configs retain their
    # historical behavior; automatic configs express Muon phases as fractions
    # of the optimizer updates implied by the runtime dataloader.
    max_steps = cfg.scheduler.max_steps
    is_auto_scheduler = isinstance(max_steps, str)
    if is_auto_scheduler and max_steps != "auto":
        raise ValueError("scheduler.max_steps must be a positive integer or 'auto'.")
    if not is_auto_scheduler and int(max_steps) <= 0:
        raise ValueError("scheduler.max_steps must be positive.")

    cooldown_frac = float(cfg.scheduler.cooldown_frac)
    if not 0.0 <= cooldown_frac <= 1.0:
        raise ValueError("scheduler.cooldown_frac must be in [0, 1].")

    post_cooldown_frac = cfg.scheduler.post_cooldown_frac
    warmup_frac = cfg.scheduler.muon_warmup_frac
    muon_cooldown_frac = cfg.scheduler.muon_cooldown_frac
    if is_auto_scheduler:
        if warmup_frac is None or muon_cooldown_frac is None:
            raise ValueError(
                "scheduler.max_steps=auto requires scheduler.muon_warmup_frac "
                "and scheduler.muon_cooldown_frac."
            )
        explicitly_configured_steps = {
            key
            for key in (
                "scheduler.post_cooldown_steps",
                "scheduler.muon_warmup_steps",
                "scheduler.muon_cooldown_steps",
            )
            if key in provided_keys
        }
        if explicitly_configured_steps:
            fields = ", ".join(sorted(explicitly_configured_steps))
            raise ValueError(
                "Automatic scheduler mode uses fractions; remove explicit "
                f"step fields: {fields}."
            )
    else:
        if cfg.scheduler.post_cooldown_steps < 0:
            raise ValueError("scheduler.post_cooldown_steps must be non-negative.")
        if cfg.scheduler.muon_warmup_steps is None:
            raise ValueError("scheduler.muon_warmup_steps is required in fixed mode.")
        if cfg.scheduler.muon_cooldown_steps is None:
            raise ValueError("scheduler.muon_cooldown_steps is required in fixed mode.")
        if int(cfg.scheduler.muon_warmup_steps) < 0:
            raise ValueError("scheduler.muon_warmup_steps must be non-negative.")
        if int(cfg.scheduler.muon_cooldown_steps) < 0:
            raise ValueError("scheduler.muon_cooldown_steps must be non-negative.")
        if warmup_frac is not None or muon_cooldown_frac is not None:
            raise ValueError(
                "Muon scheduler fractions require scheduler.max_steps=auto."
            )
        if post_cooldown_frac is not None:
            raise ValueError(
                "scheduler.post_cooldown_frac requires scheduler.max_steps=auto."
            )

    if post_cooldown_frac is not None and not 0.0 <= float(post_cooldown_frac) < 1.0:
        raise ValueError("scheduler.post_cooldown_frac must be in [0, 1).")
    if (
        post_cooldown_frac is not None
        and float(post_cooldown_frac) > 0.0
        and cooldown_frac <= 0.0
    ):
        raise ValueError(
            "scheduler.post_cooldown_frac > 0 requires scheduler.cooldown_frac > 0."
        )
    if warmup_frac is not None and not 0.0 <= float(warmup_frac) <= 1.0:
        raise ValueError("scheduler.muon_warmup_frac must be in [0, 1].")
    if muon_cooldown_frac is not None and not 0.0 <= float(muon_cooldown_frac) <= 1.0:
        raise ValueError("scheduler.muon_cooldown_frac must be in [0, 1].")
    if (
        warmup_frac is not None
        and muon_cooldown_frac is not None
        and float(warmup_frac) + float(muon_cooldown_frac) > 1.0
    ):
        raise ValueError(
            "scheduler.muon_warmup_frac + scheduler.muon_cooldown_frac must be <= 1."
        )

    # Reject removed / ignored fields that must not appear in configs.
    if "data.random_smiles_prob" in provided_keys:
        raise ValueError(
            "data.random_smiles_prob is no longer supported. "
            "Use data.modifiers with "
            "[{type: random_smiles, prob: <float>}] instead."
        )
    if any(
        key == "data.tokenization_kwargs" or key.startswith("data.tokenization_kwargs.")
        for key in provided_keys
    ):
        raise ValueError(
            "data.tokenization_kwargs is not used during pretraining "
            "(the tokenizer artifact is loaded from data.tokenizer_path). "
            "Remove tokenization_kwargs from the config."
        )

    # Weight-decay alias resolution
    has_old_wd = "optimizer.weight_decay" in provided_keys
    has_muon_wd = "optimizer.muon_weight_decay" in provided_keys
    if has_old_wd and has_muon_wd:
        old_val = float(cfg.optimizer.weight_decay)
        new_val = float(cfg.optimizer.muon_weight_decay)
        if old_val != new_val:
            raise ValueError(
                "Conflicting optimizer.weight_decay "
                f"({old_val}) and optimizer.muon_weight_decay ({new_val}). "
                "Use only optimizer.muon_weight_decay "
                "(optimizer.weight_decay is deprecated)."
            )
    if has_old_wd:
        warnings.warn(
            "optimizer.weight_decay is deprecated; use "
            "optimizer.muon_weight_decay (Muon) and "
            "optimizer.adam_weight_decay (AdamW).",
            DeprecationWarning,
            stacklevel=2,
        )
        cfg.optimizer.muon_weight_decay = float(cfg.optimizer.weight_decay)
    cfg.optimizer.weight_decay = None

    # Adam betas / eps validation
    betas = list(cfg.optimizer.betas)
    if len(betas) != 2:
        raise ValueError(f"optimizer.betas must have exactly two values, got {betas!r}")
    for beta in betas:
        if not (0.0 <= float(beta) < 1.0):
            raise ValueError(f"optimizer.betas values must be in [0, 1), got {betas!r}")
    cfg.optimizer.betas = (float(betas[0]), float(betas[1]))
    if float(cfg.optimizer.adam_eps) <= 0.0:
        raise ValueError(
            f"optimizer.adam_eps must be positive, got {cfg.optimizer.adam_eps}"
        )
    adam_lr_multipliers = {
        "adam_lm_head_lr_multiplier": cfg.optimizer.adam_lm_head_lr_multiplier,
        "adam_scalar_lr_multiplier": cfg.optimizer.adam_scalar_lr_multiplier,
        "adam_embedding_lr_multiplier": cfg.optimizer.adam_embedding_lr_multiplier,
    }
    for name, value in adam_lr_multipliers.items():
        if float(value) <= 0.0:
            raise ValueError(f"optimizer.{name} must be positive, got {value}")

    shuffle_chunk_size = int(cfg.data.shuffle_chunk_size)
    if shuffle_chunk_size == 0 or shuffle_chunk_size < -1:
        raise ValueError(
            "data.shuffle_chunk_size must be -1 (global shuffle) or a positive "
            f"integer, got {cfg.data.shuffle_chunk_size}"
        )
    cfg.data.shuffle_chunk_size = shuffle_chunk_size

    # Sequence length: data.max_length is authoritative. Legacy model.max_seq_len
    # is stripped before merge; compare using the stashed removed value.
    if "model.max_seq_len" in provided_keys:
        if "model.max_seq_len" not in removed_values:
            raise ValueError(
                "model.max_seq_len was provided but could not be read for validation."
            )
        model_len = int(removed_values["model.max_seq_len"])
        data_len = int(cfg.data.max_length)
        if model_len != data_len:
            raise ValueError(
                f"model.max_seq_len ({model_len}) differs from "
                f"data.max_length ({data_len}). "
                "data.max_length is authoritative; remove model.max_seq_len "
                "or set both to the same value."
            )
        warnings.warn(
            "model.max_seq_len is deprecated; sequence length is taken from "
            "data.max_length only.",
            DeprecationWarning,
            stacklevel=2,
        )

    # Resume flags
    if cfg.training.weights_only_resume and (
        cfg.training.legacy_optimizer_update_step is not None
    ):
        raise ValueError(
            "training.weights_only_resume and "
            "training.legacy_optimizer_update_step are mutually exclusive."
        )
    if (
        cfg.training.legacy_optimizer_update_step is not None
        and int(cfg.training.legacy_optimizer_update_step) < 0
    ):
        raise ValueError("training.legacy_optimizer_update_step must be non-negative.")
    if cfg.training.weights_only_resume and not cfg.training.resume_ckpt:
        raise ValueError(
            "training.weights_only_resume=true requires training.resume_ckpt."
        )
    if (
        cfg.training.legacy_optimizer_update_step is not None
        and not cfg.training.resume_ckpt
    ):
        raise ValueError(
            "training.legacy_optimizer_update_step requires training.resume_ckpt."
        )
    if cfg.training.allow_partial_weights and not cfg.training.weights_only_resume:
        raise ValueError(
            "training.allow_partial_weights requires training.weights_only_resume=true."
        )


def load_config(
    path: str | None = None,
    overrides: list[str] | None = None,
) -> Config:
    """
    Load configuration from YAML file with optional CLI overrides.

    Args:
        path: Path to YAML config file (optional). If not provided, uses defaults.
        overrides: List of dot-notation overrides (e.g., ["data.batch_size=128"])

    Returns:
        Config object with merged values from defaults, file, and overrides.

    Examples:
        >>> config = load_config("config.yaml")
        >>> config = load_config("config.yaml", overrides=["data.batch_size=128"])
        >>> config = load_config(overrides=["model.model_dim=256"])  # defaults + overrides
    """
    # Start with schema defaults
    schema: DictConfig = OmegaConf.structured(Config)
    provided_keys: set[str] = set()
    removed_values: dict[str, Any] = {}

    # Merge file config if provided
    if path:
        file_cfg = OmegaConf.load(path)
        provided_keys |= _collect_leaf_keys(file_cfg)
        schema, removed = _merge_allowing_removed_keys(schema, file_cfg)
        removed_values.update(removed)

    # Merge CLI overrides if provided
    if overrides:
        cli_cfg = OmegaConf.from_dotlist(overrides)
        provided_keys |= _collect_leaf_keys(cli_cfg)
        schema, removed = _merge_allowing_removed_keys(schema, cli_cfg)
        removed_values.update(removed)

    _normalize_and_validate_config(schema, provided_keys, removed_values)

    # Convert to typed Config object
    config: Config = OmegaConf.to_object(schema)
    # OmegaConf may coerce tuples to lists; keep betas as a 2-tuple.
    config.optimizer.betas = (
        float(config.optimizer.betas[0]),
        float(config.optimizer.betas[1]),
    )
    return config


_REMOVED_DATA_KEYS = frozenset({"random_smiles_prob", "tokenization_kwargs"})
_REMOVED_MODEL_KEYS = frozenset({"max_seq_len"})


def _merge_allowing_removed_keys(
    schema: DictConfig, incoming: DictConfig
) -> tuple[DictConfig, dict[str, Any]]:
    """Merge while preserving removed keys in provided_keys validation.

    Removed keys are stripped before the structured merge so OmegaConf does
    not raise, then validated in ``_normalize_and_validate_config``. Returns
    ``(merged_schema, removed_values)`` where removed_values maps dotted keys
    to their original values (needed for legacy ``model.max_seq_len`` checks).
    """
    incoming = OmegaConf.create(OmegaConf.to_container(incoming, resolve=True))
    removed_values: dict[str, Any] = {}
    if "data" in incoming and incoming.data is not None:
        data_node = incoming.data
        if isinstance(data_node, (dict, DictConfig)):
            for key in _REMOVED_DATA_KEYS:
                if key in data_node:
                    removed_values[f"data.{key}"] = data_node[key]
                    del data_node[key]
    if "model" in incoming and incoming.model is not None:
        model_node = incoming.model
        if isinstance(model_node, (dict, DictConfig)):
            for key in _REMOVED_MODEL_KEYS:
                if key in model_node:
                    removed_values[f"model.{key}"] = model_node[key]
                    del model_node[key]
    return OmegaConf.merge(schema, incoming), removed_values


def _sanitize_config_node(cfg: DictConfig) -> DictConfig:
    """Remove deprecated aliases from a structured config before serialization."""
    cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    if (
        "optimizer" in cfg
        and cfg.optimizer is not None
        and "weight_decay" in cfg.optimizer
    ):
        del cfg.optimizer.weight_decay
    if "model" in cfg and cfg.model is not None and "max_seq_len" in cfg.model:
        del cfg.model.max_seq_len
    return cfg


def validate_tokenizer_assertions(config: Config, tokenizer: Any) -> None:
    """Raise if config representation/tokenization disagree with the artifact."""
    tok_repr = tokenizer.representation.name
    tok_tok = tokenizer.tokenization.name
    if config.data.representation != tok_repr:
        raise ValueError(
            f"data.representation={config.data.representation!r} does not "
            f"match tokenizer artifact representation={tok_repr!r} "
            f"(loaded from {config.data.tokenizer_path})."
        )
    if config.data.tokenization != tok_tok:
        raise ValueError(
            f"data.tokenization={config.data.tokenization!r} does not "
            f"match tokenizer artifact tokenization={tok_tok!r} "
            f"(loaded from {config.data.tokenizer_path})."
        )


def save_config(config: Config, path: str) -> None:
    """
    Save configuration to YAML file.

    Args:
        config: Config object to save
        path: Path to save the YAML file
    """
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    cfg = _sanitize_config_node(OmegaConf.structured(config))
    OmegaConf.save(cfg, path)


def create_default_config(path: str) -> None:
    """
    Create a default configuration file with all default values.

    Args:
        path: Path to save the configuration file
    """
    save_config(Config(), path)
    print(f"Default configuration saved to {path}")


if __name__ == "__main__":
    # Create example config file
    create_default_config("config_example.yaml")
