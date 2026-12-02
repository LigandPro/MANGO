"""Shared helper utilities for RL training entrypoints."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import pytorch_lightning as pl
import torch
from pytorch_lightning.callbacks import Callback

logger = logging.getLogger(__name__)

def save_agent_checkpoint(agent: pl.LightningModule, filepath: Path) -> None:
    """Save agent module in Lightning-compatible checkpoint format.

    Args:
        agent: Agent module to serialize.
        filepath: Output path for checkpoint file.
    """
    checkpoint = {
        "state_dict": agent.state_dict(),
        "hyper_parameters": dict(agent.hparams) if hasattr(agent, "hparams") else {},
        "pytorch-lightning_version": pl.__version__,
    }
    torch.save(checkpoint, filepath)


class AgentCheckpointCallback(Callback):
    """Save agent-only checkpoints during RL training."""

    def __init__(
        self,
        dirpath: str,
        last_path: str,
        every_n_steps: int = 500,
        monitor: str = "train/mean_score",
        mode: str = "max",
        agent_attr_name: str = "agent",
    ) -> None:
        """Initialize callback parameters.

        Args:
            dirpath: Directory where checkpoints are written.
            last_path: Path where the latest checkpoint is always overwritten.
            every_n_steps: Save frequency in training steps.
            monitor: Metric name used for ranking.
            mode: Ranking mode, ``max`` or ``min``.
            agent_attr_name: Attribute containing agent module on LightningModule.
        """
        super().__init__()
        self.dirpath = Path(dirpath)
        self.last_path = Path(last_path)
        self.best_path = self.dirpath / "best.ckpt"
        self.every_n_steps = every_n_steps
        self.monitor = monitor
        self.mode = mode
        self.agent_attr_name = agent_attr_name
        self.best_score: float | None = None
        self.has_saved_best = False
        self._step_counter = 0

    def on_train_batch_end(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
        outputs: Any,
        batch: Any,
        batch_idx: int,
    ) -> None:
        """Save checkpoint at configured interval."""
        del outputs, batch, batch_idx
        self._step_counter += 1
        if self._step_counter % self.every_n_steps != 0:
            return

        self._save_last_and_maybe_best(trainer=trainer, pl_module=pl_module)

    def on_train_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        """Ensure last and best checkpoints exist when training completes."""
        self._save_last_and_maybe_best(trainer=trainer, pl_module=pl_module)
        if not self.has_saved_best:
            agent = self._get_agent(pl_module=pl_module)
            self.dirpath.mkdir(parents=True, exist_ok=True)
            save_agent_checkpoint(agent, self.best_path)
            self.has_saved_best = True
            print(f"Saved fallback best agent checkpoint: {self.best_path}")

    def _save_last_and_maybe_best(
        self, trainer: pl.Trainer, pl_module: pl.LightningModule
    ) -> None:
        """Save latest agent and update best checkpoint on metric improvement."""
        agent = self._get_agent(pl_module=pl_module)
        self.last_path.parent.mkdir(parents=True, exist_ok=True)
        self.dirpath.mkdir(parents=True, exist_ok=True)
        score_value = self._extract_score(trainer=trainer)

        start = time.perf_counter()
        save_agent_checkpoint(agent, self.last_path)
        elapsed = time.perf_counter() - start
        print(f"Saved latest agent checkpoint: {self.last_path} ({elapsed:.2f}s)")

        if self._is_improved(score_value=score_value):
            save_agent_checkpoint(agent, self.best_path)
            self.best_score = score_value
            self.has_saved_best = True
            print(f"Updated best agent checkpoint: {self.best_path}")

    def _get_agent(self, pl_module: pl.LightningModule) -> pl.LightningModule:
        """Return the trainable agent module from the Lightning module."""
        agent = getattr(pl_module, self.agent_attr_name, None)
        if agent is None:
            raise AttributeError(
                f"Expected attribute '{self.agent_attr_name}' on LightningModule."
            )
        return agent

    def _extract_score(self, trainer: pl.Trainer) -> float:
        """Read monitored metric value from callback metrics."""
        current_score = trainer.callback_metrics.get(self.monitor)
        if current_score is None:
            raise RuntimeError(f"Checkpoint metric {self.monitor!r} was not logged")
        if hasattr(current_score, "item"):
            return float(current_score.item())
        return float(current_score)

    def _is_improved(self, score_value: float) -> bool:
        """Return True when monitored score improves according to mode."""
        if self.best_score is None:
            return True
        if self.mode == "max":
            return score_value > self.best_score
        if self.mode == "min":
            return score_value < self.best_score
        raise ValueError(f"Unsupported mode '{self.mode}'. Use 'max' or 'min'.")
