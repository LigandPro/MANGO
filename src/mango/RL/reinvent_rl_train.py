"""REINVENT RL model construction and training."""

import logging
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path

import pytorch_lightning as pl
from pytorch_lightning.callbacks import Callback, EarlyStopping, LearningRateMonitor
from pytorch_lightning.loggers import CSVLogger

from mango.mol_tokenizers.tokenizer import MolecularTokenizer
from mango.RL.config import RLTrainingConfig

# Import our local modules
from mango.RL.reinvent_rl import MANGORL
from mango.RL.train_helpers import (
    AgentCheckpointCallback,
    save_agent_checkpoint,
)

logger = logging.getLogger(__name__)


def build_mango_rl_model(
    config: RLTrainingConfig,
    tokenizer: MolecularTokenizer,
    reward_fn: Callable[[list[str | None]], list[float]],
    curriculum_runtime: object | None = None,
) -> MANGORL:
    """Create and return the RL Lightning module.

    Args:
        config: Training configuration.
        tokenizer: SMILES tokenizer.
        reward_fn: Reward function used by REINVENT updates.
        curriculum_runtime: Optional curriculum runtime controller.

    Returns:
        Configured `MANGORL` Lightning module.
    """
    diversity_dict = asdict(config.diversity)
    return MANGORL(
        prior_ckpt=config.model.prior_ckpt,
        agent_ckpt=config.model.agent_ckpt,
        tokenizer=tokenizer,
        reward_fn=reward_fn,
        sigma=config.rl.sigma,
        batch_size=config.rl.batch_size,
        max_length=config.rl.max_length,
        learning_rate=config.rl.learning_rate,
        n_steps=config.rl.n_steps,
        kl_coef=config.rl.kl_coef,
        entropy_coef=config.rl.entropy_coef,
        training_temperature=config.rl.training_temperature,
        prior_device=config.model.prior_device,
        optimizer=config.rl.optimizer,
        diversity_config=diversity_dict,
        adaptive_temperature_config=asdict(config.rl.adaptive_temperature),
        curriculum_runtime=curriculum_runtime,
    )


def build_training_callbacks(
    config: RLTrainingConfig,
    *,
    extra_callbacks: list[Callback] | None = None,
) -> list[Callback]:
    """Build callbacks for RL training.

    Args:
        config: Training configuration.
        extra_callbacks: Optional caller-supplied callbacks.

    Returns:
        List of configured callbacks.
    """
    callbacks: list[Callback] = []

    if config.training.save_checkpoint:
        callbacks.append(
            AgentCheckpointCallback(
                dirpath=f"{config.training.output_dir}/checkpoints",
                last_path=f"{config.training.output_dir}/final_agent.ckpt",
                every_n_steps=config.training.checkpoint_every_n_steps,
                monitor="train/mean_score",
                mode="max",
            )
        )

    if config.training.early_stopping:
        callbacks.append(
            EarlyStopping(
                monitor="train/mean_score",
                patience=config.training.early_stopping_patience,
                min_delta=config.training.early_stopping_min_delta,
                mode="max",
            )
        )

    callbacks.append(LearningRateMonitor(logging_interval="step"))

    if extra_callbacks:
        callbacks.extend(extra_callbacks)

    return callbacks


def build_trainer(
    config: RLTrainingConfig,
    callbacks: list[Callback],
) -> pl.Trainer:
    """Build PyTorch Lightning trainer from config and callbacks."""
    pl_logger = CSVLogger(
        save_dir=config.training.log_dir,
        name=config.training.experiment_name,
    )
    return pl.Trainer(
        max_epochs=config.training.num_epochs,
        accelerator=config.training.accelerator,
        devices=config.training.devices,
        precision=config.training.precision,
        callbacks=callbacks,
        logger=pl_logger,
        log_every_n_steps=config.training.log_every_n_steps,
        gradient_clip_val=config.training.gradient_clip_val,
        enable_checkpointing=config.training.save_checkpoint,
        enable_progress_bar=True,
    )


def fit_trainer(
    trainer: pl.Trainer,
    model: MANGORL,
    config: RLTrainingConfig,
) -> None:
    """Run trainer.fit with a standard status message."""
    print(f"Starting REINVENT RL training for {config.rl.n_steps} steps...")
    trainer.fit(model)


def maybe_save_final_agent_checkpoint(
    config: RLTrainingConfig,
    model: MANGORL,
) -> None:
    """Persist `final_agent.ckpt` when periodic checkpointing is disabled."""
    if config.training.save_checkpoint or not config.training.save_final_checkpoint:
        return
    final_path = Path(config.training.output_dir) / "final_agent.ckpt"
    final_path.parent.mkdir(parents=True, exist_ok=True)
    save_agent_checkpoint(model.agent, final_path)
    print(f"Saved final agent checkpoint to: {final_path}")


def train(
    config: RLTrainingConfig,
    tokenizer: MolecularTokenizer,
    reward_fn: Callable[[list[str | None]], list[float]],
    curriculum_runtime: object | None = None,
    extra_callbacks: list[Callback] | None = None,
) -> tuple[MANGORL, pl.Trainer]:
    """
    Train the RL model.

    Args:
        config: Training configuration.
        tokenizer: SMILES tokenizer.
        reward_fn: Reward function.
        curriculum_runtime: Optional curriculum runtime controller.
        extra_callbacks: Optional additional callbacks from callers.

    Returns:
        Tuple of `(trained model, trainer)`.
    """
    if config.seed is not None:
        pl.seed_everything(config.seed)
    model = build_mango_rl_model(
        config=config,
        tokenizer=tokenizer,
        reward_fn=reward_fn,
        curriculum_runtime=curriculum_runtime,
    )
    callbacks = build_training_callbacks(
        config=config,
        extra_callbacks=extra_callbacks,
    )
    trainer = build_trainer(config=config, callbacks=callbacks)
    fit_trainer(trainer=trainer, model=model, config=config)
    maybe_save_final_agent_checkpoint(config=config, model=model)
    return model, trainer


def main():
    """Compatibility entry point; accepts the same options as mango.rl_cli."""
    from mango.rl_cli import main as run
    run()


if __name__ == "__main__":
    main()
