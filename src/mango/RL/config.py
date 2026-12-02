"""Configuration management for REINVENT RL training using OmegaConf."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from omegaconf import DictConfig, OmegaConf


@dataclass
class ModelConfig:
    """Model checkpoint paths configuration."""

    prior_ckpt: str = "artifacts/prior.ckpt"
    agent_ckpt: str = "artifacts/prior.ckpt"  # Usually starts from prior
    prior_device: str | None = None  # e.g., "cuda:1" or "cpu" to offload prior


@dataclass
class TokenizerConfig:
    """Tokenizer configuration."""

    tokenizer_path: str = "artifacts/tokenizer"


@dataclass
class DiversityConfig:
    """Diversity filter configuration for preventing mode collapse."""

    # Experience replay settings
    use_experience_replay: bool = False
    replay_capacity: int = 1000
    replay_threshold: float = 0.8  # Keep top 20% by score
    replay_sample_every_n_steps: int = 10
    replay_sample_size: int = 16
    replay_sampling_strategy: str = "uniform"  # "uniform" or "weighted"

    # Scaffold memory settings
    use_scaffold_memory: bool = False
    scaffold_capacity: int = 500
    scaffold_penalty_strength: float = 0.5
    scaffold_penalty_threshold: int = 5  # Start penalizing after this many occurrences

    # SMILES repetition memory settings (REINVENT path)
    use_smiles_repetition_memory: bool = False
    smiles_repetition_capacity: int = 10000
    smiles_repetition_weight: float = 0.1


@dataclass
class AdaptiveTemperatureConfig:
    """Adaptive training-temperature scheduler configuration."""

    enabled: bool = False
    monitor: str = "train/mean_score"
    plateau_window: int = 200
    min_delta: float = 0.005
    require_non_decreasing: bool = True
    decline_delta: float = 0.001
    low_reward_threshold: float = 0.45
    scale: float = 1.15
    cooldown_steps: int = 200
    max_temperature: float = 1.8
    max_increases: int = 8
    warmup_steps: int = 200


@dataclass
class RLConfig:
    """REINVENT RL-specific configuration."""

    sigma: float = 60.0
    training_temperature: float = 1.0
    batch_size: int = 64
    max_length: int = 100
    learning_rate: float = 5e-4
    n_steps: int = 3000
    kl_coef: float = 0.5  # KL penalty from prior (prevents drift)
    entropy_coef: float = 0.01  # Entropy bonus (prevents mode collapse)
    optimizer: str = "Adam"
    adaptive_temperature: AdaptiveTemperatureConfig = field(
        default_factory=AdaptiveTemperatureConfig
    )


@dataclass
class CurriculumTerminationConfig:
    """Per-stage termination settings for curriculum learning."""

    type: str = "fixed_steps"  # "simple", "fixed_steps", or "plateau"
    min_steps: int = 0
    max_steps: int = 100
    target_mean_score: float | None = None
    window: int = 10
    min_delta: float = 0.01


@dataclass
class CurriculumStageConfig:
    """Configuration for one curriculum stage."""

    name: str = "stage"
    reward_config: str | None = None
    sigma: float | None = None
    training_temperature: float | None = None
    termination: CurriculumTerminationConfig = field(
        default_factory=CurriculumTerminationConfig
    )


@dataclass
class CurriculumTransitionConfig:
    """Transition behavior toggles between curriculum stages."""

    reset_adaptive_temperature: bool = False
    reset_replay: bool = False


@dataclass
class CurriculumConfig:
    """Curriculum-learning configuration."""

    enabled: bool = False
    mode: str = "auto"
    memory_policy: str = "retain"  # "retain", "purge_scaffold", "purge_all"
    on_transition: CurriculumTransitionConfig = field(
        default_factory=CurriculumTransitionConfig
    )
    stages: list[CurriculumStageConfig] = field(default_factory=list)


@dataclass
class MetricConfig:
    """Single metric configuration."""

    category: str  # e.g., "descriptors", "similarity", "custom"
    name: str  # e.g., "qed", "MolLogP", "tanimoto_similarity"
    weight: float = 1.0
    mode: str = "max"  # "min", "max", or "between"
    modifier: str | None = (
        None  # e.g., "linear_threshold", "gaussian_threshold", "step_threshold", "min_max_scale"
    )
    kwargs: dict[str, Any] = field(default_factory=dict)


@dataclass
class RewardConfig:
    """Reward function configuration."""

    reward_config: str | None = None  # Path to reward config YAML file
    metrics: list[MetricConfig] = field(default_factory=list)
    invalid_penalty: float = -1.0
    aggregation: str = "arithmetic"  # "arithmetic" or "geometric"

    @classmethod
    def from_yaml(cls, path: str) -> "RewardConfig":
        """
        Load reward configuration from YAML file using OmegaConf.

        Args:
            path: Path to reward config YAML file

        Returns:
            RewardConfig object with metrics loaded from file
        """
        # Load YAML with OmegaConf
        cfg = OmegaConf.load(path)

        # Convert metrics to MetricConfig objects
        metrics = []
        for metric_dict in cfg.get("metrics", []):
            # Convert DictConfig to dict if needed
            if isinstance(metric_dict, DictConfig):
                metric_dict = OmegaConf.to_container(metric_dict, resolve=True)
            metrics.append(MetricConfig(**metric_dict))

        return cls(
            reward_config=path,
            metrics=metrics,
            invalid_penalty=cfg.get("invalid_penalty", -1.0),
            aggregation=cfg.get("aggregation", "arithmetic"),
        )


@dataclass
class TrainingConfig:
    """Training configuration."""

    output_dir: str = "outputs/rl"
    log_dir: str = "outputs/rl/logs"
    experiment_name: str = "reinvent_rl"
    num_epochs: int = 1  # For RL, we typically use n_steps not epochs
    accelerator: str = "gpu"
    devices: int = 1
    precision: str = "bf16-mixed"
    gradient_clip_val: float = 1.0
    log_every_n_steps: int = 10

    # Checkpoint settings
    save_checkpoint: bool = True
    save_final_checkpoint: bool = True
    checkpoint_every_n_steps: int = 500

    # Early stopping (less useful for RL, see docstring)
    # For RL, early stopping is generally not recommended because:
    # 1. The reward landscape is non-stationary (agent changes what it generates)
    # 2. There's no clear "validation" metric
    # 3. REINVENT paper uses fixed number of steps
    # However, can be useful to stop when reward plateaus
    early_stopping: bool = False
    early_stopping_patience: int = 10
    early_stopping_min_delta: float = 0.01


@dataclass
class RLTrainingConfig:
    """Complete RL training configuration."""

    model: ModelConfig = field(default_factory=ModelConfig)
    tokenizer: TokenizerConfig = field(default_factory=TokenizerConfig)
    rl: RLConfig = field(default_factory=RLConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)
    diversity: DiversityConfig = field(default_factory=DiversityConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    curriculum: CurriculumConfig = field(default_factory=CurriculumConfig)

    seed: int | None = 42

    def to_dict(self) -> dict:
        """
        Convert configuration to dictionary.

        Returns:
            Dictionary representation of the configuration
        """
        cfg = OmegaConf.structured(self)
        return OmegaConf.to_container(cfg, resolve=True)


def load_config(
    path: str | None = None,
    overrides: list[str] | None = None,
) -> RLTrainingConfig:
    """
    Load RL configuration from YAML file with optional CLI overrides.

    This function handles:
    - Loading base config from YAML
    - Applying CLI overrides (dot notation)
    - Special handling for reward_config (loads nested YAML if path provided)

    Args:
        path: Path to YAML config file (optional). If not provided, uses defaults.
        overrides: List of dot-notation overrides (e.g., ["rl.batch_size=128"])

    Returns:
        RLTrainingConfig object with merged values from defaults, file, and overrides.

    Examples:
        >>> config = load_config("examples/rl/basic.yaml")
        >>> config = load_config("examples/rl/basic.yaml", overrides=["rl.batch_size=256"])
        >>> config = load_config(overrides=["rl.sigma=80.0"])  # defaults + overrides
    """
    # Start with schema defaults
    schema: DictConfig = OmegaConf.structured(RLTrainingConfig)

    # Merge file config if provided
    if path:
        file_cfg = OmegaConf.load(path)
        schema = OmegaConf.merge(schema, file_cfg)

    # Merge CLI overrides if provided
    if overrides:
        cli_cfg = OmegaConf.from_dotlist(overrides)
        schema = OmegaConf.merge(schema, cli_cfg)

    # Convert to typed object
    config = OmegaConf.to_object(schema)

    # Special handling for reward_config: load nested YAML if path provided
    if config.reward.reward_config is not None:
        reward_config_path = config.reward.reward_config
        config.reward = RewardConfig.from_yaml(reward_config_path)

    return config


def save_config(config: RLTrainingConfig, path: str) -> None:
    """
    Save RL configuration to YAML file.

    Args:
        config: RLTrainingConfig object to save
        path: Path to save the YAML file
    """
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    cfg = OmegaConf.structured(config)
    OmegaConf.save(cfg, path)


def create_default_config(path: str) -> None:
    """
    Create a default RL configuration file with all default values.

    Args:
        path: Path to save the configuration file
    """
    save_config(RLTrainingConfig(), path)
    print(f"Default RL configuration saved to {path}")


if __name__ == "__main__":
    create_default_config("rl_config_example.yaml")
