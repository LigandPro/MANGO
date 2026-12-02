"""
Training script for Modded GPT on molecular generation (SMILES) task.
Uses PyTorch Lightning for clean, modular training code.

IMPORTANT: Run from project root:
    cd /path/to/MANGO
    uv run python -m mango.train.train_modded_gpt --config config.yaml
"""

import logging
import math
import os
import sys
import threading
import warnings
from contextlib import nullcontext
from datetime import timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pytorch_lightning as pl
import torch
import torch.distributed as dist
import torch.nn.functional as F
from lightning_fabric.plugins.environments import LightningEnvironment
from pytorch_lightning.callbacks import (
    EarlyStopping,
    LearningRateMonitor,
    ModelCheckpoint,
)
from pytorch_lightning.loggers import CSVLogger, TensorBoardLogger
from pytorch_lightning.strategies import DDPStrategy
from torch.utils.data import DataLoader, Dataset, Sampler

from mango.mol_tokenizers.factory import TokenizerFactory
from mango.mol_tokenizers.tokenizer import MolecularTokenizer
from mango.optimizers.muon import SimplifiedNorMuon
from mango.train.config import (
    Config,
    create_default_config,
    load_config,
    save_config,
    validate_tokenizer_assertions,
)

# Import our local modules
from mango.train.modded_gpt import GPT, MODDED_GPT_NUM_LAYERS

warnings.filterwarnings("ignore")

if TYPE_CHECKING:
    pass

_collate_debug_logged = False
_DDP_FLOW_BARRIER_TRACEPOINTS = {
    "pre_setup",
    "post_setup",
    "_CheckpointConnector.resume_end",
    "run-stage",
    "train_dataloader()",
}

# Module logger
logger = logging.getLogger(__name__)


def _get_process_rank() -> int:
    # LOCAL_RANK must be checked before SLURM_PROCID: when Lightning's own
    # SubprocessScriptLauncher spawns DDP ranks under a *single* Slurm task
    # (e.g. `--ntasks=1 --gpus=3`), it sets LOCAL_RANK/NODE_RANK per child
    # process but never touches SLURM_PROCID, which stays fixed at whatever
    # the single parent Slurm task had (usually "0") and is inherited
    # unchanged by every child. Checking SLURM_PROCID first would then make
    # every rank identify as rank 0. LOCAL_RANK (combined with NODE_RANK) is
    # only unset in "true" multi-task Slurm launches without torchrun/
    # Lightning subprocess spawning, where SLURM_PROCID is the correct and
    # only per-process rank signal, so it remains the final fallback.
    raw_rank = os.environ.get("RANK")
    if raw_rank is not None:
        try:
            return int(raw_rank)
        except ValueError:
            pass

    # NODE_RANK is only trustworthy combined with LOCAL_RANK when there is a
    # single node (the supported case for Lightning's subprocess launcher
    # under Slurm here); for multi-node runs fall through to SLURM_PROCID,
    # which Slurm sets correctly per node in that case.
    raw_local_rank = os.environ.get("LOCAL_RANK")
    raw_node_rank = os.environ.get("NODE_RANK", "0")
    if raw_local_rank is not None and raw_node_rank == "0":
        try:
            return int(raw_local_rank)
        except ValueError:
            pass

    raw_slurm_procid = os.environ.get("SLURM_PROCID")
    if raw_slurm_procid is not None:
        try:
            return int(raw_slurm_procid)
        except ValueError:
            pass

    return 0


def _ddp_flow_debug_enabled() -> bool:
    return os.environ.get("MANGO_DEBUG_DDP_FLOW") == "1"


def _log_ddp_flow(message: str, *args: Any) -> None:
    if not _ddp_flow_debug_enabled():
        return
    logger.info(
        "[DDP-FLOW rank=%s pid=%s] " + message,
        _get_process_rank(),
        os.getpid(),
        *args,
    )


def _skipped_lightning_barriers() -> set[str]:
    raw = os.environ.get("MANGO_SKIP_LIGHTNING_BARRIERS", "")
    if not raw:
        return set()
    return {item.strip() for item in raw.split(",") if item.strip()}


def _is_global_zero_process() -> bool:
    return _get_process_rank() == 0


def _prepare_run_directory(config: Config) -> None:
    """Resolve ``output_dir`` to ``<output_dir>/<experiment_name>`` in place.

    Guards against silently overwriting a previous run: if the resolved
    directory already exists and contains any files or subfolders, this
    raises instead of mixing artifacts from two runs together.

    Full checkpoint resume (``resume_ckpt`` set, ``weights_only_resume`` false)
    is allowed into a non-empty run directory when the checkpoint path resolves
    under that run directory. Weights-only loads are treated as new experiments
    and still require an empty/new directory.

    Only rank 0 performs the existence check and creates the directory, since
    every rank runs this module's ``__main__`` independently under
    ``torchrun`` and a per-rank check would race against rank 0 creating (and
    populating) the directory first.

    Configs that leave ``experiment_name`` unset skip this entirely and use
    ``output_dir`` as-is, preserving legacy behavior.
    """
    if not config.training.experiment_name:
        return

    run_dir = Path(config.training.output_dir) / config.training.experiment_name
    if _is_global_zero_process():
        allow_existing = _allows_resume_into_existing_run_dir(config, run_dir)
        if run_dir.exists() and any(run_dir.iterdir()) and not allow_existing:
            raise FileExistsError(
                f"Run directory already exists and is not empty: {run_dir}. "
                "Pick a different training.experiment_name or clear the directory. "
                "Full resume into this directory requires training.resume_ckpt "
                "under the run directory and training.weights_only_resume=false."
            )
        run_dir.mkdir(parents=True, exist_ok=True)
    config.training.output_dir = str(run_dir)


def _allows_resume_into_existing_run_dir(config: Config, run_dir: Path) -> bool:
    """Return True when full resume may continue in a non-empty run directory."""
    resume_ckpt = config.training.resume_ckpt
    if not resume_ckpt or config.training.weights_only_resume:
        return False
    ckpt_path = Path(resume_ckpt).expanduser().resolve()
    if not ckpt_path.is_file():
        return False
    try:
        ckpt_path.relative_to(run_dir.resolve())
    except ValueError:
        return False
    return True


def _validate_resume_paths(config: Config) -> None:
    """Validate resume checkpoint path exists before run-directory setup."""
    resume_ckpt = config.training.resume_ckpt
    if resume_ckpt is None:
        return
    ckpt_path = Path(resume_ckpt).expanduser()
    if not ckpt_path.is_file():
        raise FileNotFoundError(
            f"training.resume_ckpt does not exist or is not a file: {ckpt_path}"
        )
    # Normalize to absolute path for later membership checks.
    config.training.resume_ckpt = str(ckpt_path.resolve())


def _is_full_resume(config: Config) -> bool:
    """True when continuing an existing run from a full Lightning checkpoint."""
    return bool(config.training.resume_ckpt) and not config.training.weights_only_resume


def _write_input_config(config: Config, *, is_full_resume: bool) -> Path | None:
    """Write pre-resolution config; skip root overwrite on full resume.

    Returns the path written, or None when deferred to the resume folder.
    """
    run_dir = Path(config.training.output_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    if is_full_resume or not _is_global_zero_process():
        return None
    path = run_dir / "config.input.yaml"
    save_config(config, str(path))
    logger.info("Input configuration saved to %s", path)
    return path


def _resolve_model_vocab_size(config: Config, tokenizer: Any) -> None:
    """Set ``config.model.vocab_size`` from the tokenizer; raise on mismatch."""
    if config.model.vocab_size is not None:
        if config.model.vocab_size != tokenizer.vocab_size:
            raise ValueError(
                f"Config model.vocab_size ({config.model.vocab_size}) differs from "
                f"tokenizer vocab_size ({tokenizer.vocab_size}) loaded from "
                f"{config.data.tokenizer_path}. Remove model.vocab_size or set it "
                "to match the tokenizer artifact."
            )
    config.model.vocab_size = tokenizer.vocab_size


def _load_weights_only_checkpoint(
    model: "ModdedGPTLightning",
    resume_ckpt: str,
    *,
    allow_partial_weights: bool,
) -> None:
    """Load model weights from a checkpoint without restoring optimizers/schedule."""
    checkpoint = torch.load(resume_ckpt, map_location="cpu", weights_only=False)
    raw_state_dict = checkpoint.get("state_dict", checkpoint)
    state_dict = {}
    for key, value in raw_state_dict.items():
        normalized = key.replace("model._orig_mod.", "model.")
        if normalized in state_dict:
            raise ValueError(f"Duplicate checkpoint key after normalization: {normalized}")
        state_dict[normalized] = value
    incompatible = model.load_state_dict(state_dict, strict=False)
    missing = list(incompatible.missing_keys)
    unexpected = list(incompatible.unexpected_keys)
    if not missing and not unexpected:
        return
    detail = f"missing_keys={missing!r}, unexpected_keys={unexpected!r}"
    if allow_partial_weights:
        for key in missing:
            logger.warning("Partial weights load: missing key %s", key)
        for key in unexpected:
            logger.warning("Partial weights load: unexpected key %s", key)
        logger.warning("Continuing with partial weights load (%s)", detail)
        return
    raise RuntimeError(
        "Weights-only resume state_dict is incompatible with the "
        f"current model ({detail}). Set "
        "training.allow_partial_weights=true for intentional "
        "transfer learning."
    )


def _get_torchelastic_world_size() -> int | None:
    raw = os.environ.get("WORLD_SIZE")
    if raw is None:
        return None
    try:
        value = int(raw)
    except ValueError:
        return None
    if value > 0:
        return value
    return None


def _default_single_node_master_addr(config: Config) -> None:
    if max(1, config.training.num_nodes) != 1:
        return
    if _resolve_world_size(config) <= 1:
        return

    current_master_addr = os.environ.get("MASTER_ADDR")
    if current_master_addr:
        return

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    logger.info(
        "Defaulted missing MASTER_ADDR for single-node distributed run to %r",
        os.environ["MASTER_ADDR"],
    )


def _resolve_world_size(config: Config) -> int:
    env_world_size = _get_torchelastic_world_size()
    if env_world_size is not None:
        return env_world_size

    devices = config.training.devices
    device_count = devices if isinstance(devices, int) else 1
    return max(1, device_count) * max(1, config.training.num_nodes)


def _resolve_trainer_devices(config: Config) -> int | list[int] | str:
    return config.training.devices


def _resolve_accumulate_grad_batches(config: Config) -> int:
    global_batch_size = config.training.global_batch_size
    if not global_batch_size:
        return 1

    world_size = _resolve_world_size(config)
    per_step_global_batch = max(1, config.data.batch_size * world_size)
    return max(1, math.ceil(global_batch_size / per_step_global_batch))


def _resolve_scheduler_steps(
    config: Config,
    *,
    num_training_batches: int,
    accumulate_grad_batches: int,
) -> dict[str, int | float | str] | None:
    """Resolve an automatic scheduler into concrete optimizer-update steps.

    Args:
        config: Runtime training configuration, mutated in automatic mode.
        num_training_batches: Per-rank batches yielded in one epoch.
        accumulate_grad_batches: Micro-batches in one optimizer-update window.

    Returns:
        Resolution metadata for logging, or None for a fixed-step schedule.
    """
    if config.scheduler.max_steps != "auto":
        return None
    if num_training_batches <= 0:
        raise ValueError("Automatic scheduler requires at least one training batch.")
    if accumulate_grad_batches <= 0:
        raise ValueError("accumulate_grad_batches must be positive.")

    warmup_frac = config.scheduler.muon_warmup_frac
    cooldown_frac = config.scheduler.muon_cooldown_frac
    if warmup_frac is None or cooldown_frac is None:
        raise ValueError("Automatic scheduler fractions were not validated.")

    updates_per_epoch = math.ceil(num_training_batches / accumulate_grad_batches)
    total_training_steps = updates_per_epoch * config.training.num_epochs
    if total_training_steps <= 0:
        raise ValueError("Automatic scheduler requires training.num_epochs > 0.")

    post_cooldown_frac = float(config.scheduler.post_cooldown_frac or 0.0)
    post_cooldown_steps = round(total_training_steps * post_cooldown_frac)
    if post_cooldown_frac > 0.0:
        post_cooldown_steps = max(1, post_cooldown_steps)
    max_steps = total_training_steps - post_cooldown_steps
    if max_steps <= 0:
        raise ValueError(
            "Automatic scheduler post-cooldown phase leaves no schedule steps."
        )

    def resolve_phase_steps(fraction: float) -> int:
        resolved = round(max_steps * fraction)
        return max(1, resolved) if fraction > 0.0 else 0

    muon_warmup_steps = resolve_phase_steps(float(warmup_frac))
    muon_cooldown_steps = resolve_phase_steps(float(cooldown_frac))
    resolution: dict[str, int | float | str] = {
        "mode": "auto",
        "num_training_batches": num_training_batches,
        "accumulate_grad_batches": accumulate_grad_batches,
        "updates_per_epoch": updates_per_epoch,
        "num_epochs": config.training.num_epochs,
        "total_training_steps": total_training_steps,
        "max_steps": max_steps,
        "cooldown_frac": float(config.scheduler.cooldown_frac),
        "post_cooldown_frac": post_cooldown_frac,
        "post_cooldown_steps": post_cooldown_steps,
        "muon_warmup_frac": float(warmup_frac),
        "muon_warmup_steps": muon_warmup_steps,
        "muon_cooldown_frac": float(cooldown_frac),
        "muon_cooldown_steps": muon_cooldown_steps,
    }

    # The input snapshot retains auto and the fractions. Runtime consumers,
    # resolved configs, and checkpoints use only concrete step counts.
    config.scheduler.max_steps = max_steps
    config.scheduler.post_cooldown_steps = post_cooldown_steps
    config.scheduler.muon_warmup_steps = muon_warmup_steps
    config.scheduler.muon_cooldown_steps = muon_cooldown_steps
    config.scheduler.post_cooldown_frac = None
    config.scheduler.muon_warmup_frac = None
    config.scheduler.muon_cooldown_frac = None
    return resolution


def _uses_multiple_processes(config: Config) -> bool:
    return _resolve_world_size(config) > 1


def _resolve_trainer_plugins(config: Config) -> list[LightningEnvironment] | None:
    if not _uses_multiple_processes(config):
        return None

    running_under_torchrun = os.environ.get("LOCAL_RANK") is not None
    running_single_task_slurm = bool(os.environ.get("SLURM_JOB_ID")) and (
        os.environ.get("SLURM_NTASKS") == "1"
    )
    if running_under_torchrun or running_single_task_slurm:
        return [LightningEnvironment()]

    return None



def _resolve_trainer_strategy(config: Config) -> str:
    strategy = config.training.strategy
    if _uses_multiple_processes(config) and strategy in {"auto", "ddp"}:
        return "ddp_find_unused_parameters_false"
    return strategy


def _build_trainer_strategy(config: Config) -> str | DDPStrategy:
    strategy = _resolve_trainer_strategy(config)
    if strategy != "ddp_find_unused_parameters_false":
        return strategy

    timeout = timedelta(minutes=max(1, config.training.ddp_timeout_minutes))
    return MANGODDPStrategy(
        find_unused_parameters=False,
        init_sync=False,
        timeout=timeout,
    )


class MANGOTrainer(pl.Trainer):
    """Trainer with a rank-local log_dir path for distributed startup stability."""

    @property
    def log_dir(self) -> str | None:
        if len(self.loggers) > 0:
            if not isinstance(self.loggers[0], (TensorBoardLogger, CSVLogger)):
                return self.loggers[0].save_dir
            return self.loggers[0].log_dir
        return self.default_root_dir


class MANGODDPStrategy(DDPStrategy):
    """DDP strategy with cluster-safe barrier semantics."""

    def setup_distributed(self) -> None:
        if self.root_device.type == "cuda":
            torch.cuda.set_device(self.root_device)
            _log_ddp_flow(
                "set cuda device %s before init_process_group", self.root_device
            )
        super().setup_distributed()

    def barrier(self, *args: Any, **kwargs: Any) -> None:
        barrier_name = args[0] if args else None
        if barrier_name in _skipped_lightning_barriers():
            _log_ddp_flow("skip barrier %r", barrier_name)
            return

        should_trace_barrier = barrier_name in _DDP_FLOW_BARRIER_TRACEPOINTS
        if should_trace_barrier:
            _log_ddp_flow("enter barrier %r", barrier_name)
        super().barrier(*args, **kwargs)
        if should_trace_barrier:
            _log_ddp_flow("exit barrier %r", barrier_name)

    def reduce(
        self,
        tensor: torch.Tensor,
        group: Any | None = None,
        reduce_op: dist.ReduceOp | str | None = "mean",
    ) -> torch.Tensor:
        """Reduce tensors without Lightning's pre-all_reduce barrier.

        Lightning 2.6 inserts a full barrier before every DDP reduce.
        On some multi-GPU clusters this hangs in fit-loop dataloader length
        checks, while upstream modded-nanogpt uses direct symmetric collectives.
        """
        if not isinstance(tensor, torch.Tensor):
            return tensor
        if not dist.is_available() or not dist.is_initialized():
            return tensor

        process_group = dist.group.WORLD if group is None else group
        divide_by_world_size = False

        if isinstance(reduce_op, str):
            normalized_reduce_op = "avg" if reduce_op == "mean" else reduce_op.lower()
            if normalized_reduce_op == "avg":
                op = dist.ReduceOp.SUM
                divide_by_world_size = True
            else:
                op = getattr(dist.ReduceOp, normalized_reduce_op.upper())
        else:
            op = reduce_op

        _log_ddp_flow("enter reduce op=%s shape=%s", op, tuple(tensor.shape))
        dist.all_reduce(tensor, op=op, group=process_group, async_op=False)

        if divide_by_world_size:
            world_size = dist.get_world_size(process_group)
            if torch.is_floating_point(tensor):
                tensor.div_(world_size)
            else:
                tensor.copy_(tensor / world_size)

        _log_ddp_flow("exit reduce op=%s", op)
        return tensor


class DDPFlowDebugCallback(pl.Callback):
    """Low-noise lifecycle logs for narrowing post-DDP-setup hangs."""

    def on_train_start(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
    ) -> None:
        _log_ddp_flow("on_train_start")

    def on_train_epoch_start(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
    ) -> None:
        _log_ddp_flow("on_train_epoch_start")

    def on_train_batch_start(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
        batch: Any,
        batch_idx: int,
    ) -> None:
        if batch_idx == 0:
            _log_ddp_flow("on_train_batch_start batch_idx=%s", batch_idx)


def setup_logging(
    output_dir: str,
    log_level: int = logging.INFO,
) -> None:
    """
    Set up logging to console and file.

    Args:
        output_dir: Directory to save log files
        log_level: Logging level (default: INFO)
    """
    # Create output directory
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    rank = _get_process_rank()
    log_name = "training.log" if rank == 0 else f"training.rank{rank}.log"
    log_file = Path(output_dir) / log_name

    # Create formatters
    detailed_formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s:%(lineno)d | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    console_formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%H:%M:%S",
    )

    # Get root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(log_level)

    # Remove existing handlers
    root_logger.handlers = []

    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(log_level)
    console_handler.setFormatter(console_formatter)
    root_logger.addHandler(console_handler)

    # File handler
    file_handler = logging.FileHandler(log_file, mode="a", encoding="utf-8")
    file_handler.setLevel(log_level)
    file_handler.setFormatter(detailed_formatter)
    root_logger.addHandler(file_handler)

    # Log setup info
    logger.info(f"Logging initialized. Log file: {log_file}")

class MolecularDataset(Dataset):
    """
    Dataset for molecular strings (SMILES, SELFIES, AIS) with tokenization.
    Supports automatic conversion from SMILES to target representation.
    """

    def __init__(
        self,
        strings: list[str],
        tokenizer: MolecularTokenizer,
        max_length: int = 512,
        apply_modifiers: bool = False,
        convert_from_smiles: bool = False,
    ):
        """
        Args:
            strings: List of molecular strings (by default SMILES)
            tokenizer: Trained MolecularTokenizer instance
            max_length: Maximum sequence length (including special tokens)
            apply_modifiers: Whether to apply modifiers (e.g., random SMILES augmentation)
            convert_from_smiles: If True, converts input SMILES to target representation
        """
        self.strings = strings
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.apply_modifiers = apply_modifiers
        self.convert_from_smiles = convert_from_smiles

    def __len__(self) -> int:
        return len(self.strings)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return self._encode(self.strings[idx])

    def _encode(self, string: str) -> dict[str, torch.Tensor]:
        """Tokenize, truncate, and pad a single molecular string.

        Args:
            string: Raw molecular string (SMILES, SELFIES, etc.)

        Returns:
            Dict with 'input_ids' and 'attention_mask' tensors of variable length.
        """
        # Convert from SMILES if needed (FIRST)
        if self.convert_from_smiles:
            try:
                string = self.tokenizer.representation.convert_from_smiles(string)
            except Exception as e:
                # If conversion fails, use UNK token
                logger.warning(f"Failed to convert SMILES '{string}': {e}")
                token_ids = [self.tokenizer.unk_token_id]
                token_ids = (
                    [self.tokenizer.bos_token_id]
                    + token_ids
                    + [self.tokenizer.eos_token_id]
                )
                attention_mask = [1] * len(token_ids)

                return {
                    "input_ids": torch.tensor(token_ids, dtype=torch.long),
                    "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
                }

        # Tokenize (modifiers applied via tokenizer if apply_modifiers=True)
        # Modifiers work on the correct representation (SELFIES/AIS/SMILES)
        if self.apply_modifiers:
            tokens = self.tokenizer.tokenize(string, apply_modifiers=True)
            token_ids = [
                self.tokenizer.token_to_id.get(t, self.tokenizer.unk_token_id)
                for t in tokens
            ]
            token_ids = (
                [self.tokenizer.bos_token_id]
                + token_ids
                + [self.tokenizer.eos_token_id]
            )
        else:
            token_ids = self.tokenizer.encode(string, add_special_tokens=True)

        # Truncate if needed
        if len(token_ids) > self.max_length:
            token_ids = token_ids[: self.max_length]
            # Ensure EOS token at end
            token_ids[-1] = self.tokenizer.eos_token_id

        attention_mask = [1] * len(token_ids)

        return {
            "input_ids": torch.tensor(token_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        }


class ChunkShuffleSampler(Sampler):
    """Memory-efficient shuffling sampler for large datasets with optional DDP sharding.

    PyTorch's default ``RandomSampler`` (``shuffle=True``) calls
    ``torch.randperm(N)`` at the start of every epoch, allocating an O(N)
    int64 tensor (~400 MB for 50M samples, repeated per rank in DDP).
    Lightning's ``DistributedSamplerWrapper`` materialises the same list, so
    using a custom sampler with Lightning's automatic DDP wrapping gives no
    benefit.

    This sampler divides the index range into fixed-size ``chunk_size`` chunks,
    shuffles the chunk order, then shuffles within each chunk, and yields
    indices lazily.  Peak memory usage is O(chunk_size) regardless of dataset
    size — typically 80 KB for the default chunk of 10 000 indices. Set
    ``chunk_size=-1`` to use one dataset-sized chunk and therefore a full NumPy
    permutation with O(dataset_size) memory use.

    When ``num_replicas > 1`` (DDP), every rank generates the *same* global
    shuffle sequence (same ``seed + epoch``) and then selects its own shard by
    striding through that sequence.  No extra memory is allocated to build the
    shard — the stride is applied on the fly.  The caller must set
    ``use_distributed_sampler=False`` on the Lightning Trainer to prevent
    Lightning from wrapping this sampler.

    The shuffling quality is identical to full randperm within the local chunk
    neighbourhood, which is sufficient for SGD.
    """

    def __init__(
        self,
        dataset_size: int,
        chunk_size: int = 10_000,
        seed: int | None = None,
        epoch: int = 0,
        num_replicas: int = 1,
        rank: int = 0,
    ):
        """
        Args:
            dataset_size: Total number of samples in the dataset.
            chunk_size: Number of consecutive indices per shuffled block.
                Larger values improve randomness at the cost of more RAM. Use
                ``-1`` to shuffle the complete dataset globally.
            seed: Base RNG seed; combined with ``epoch`` so each epoch sees a
                different permutation.
            epoch: Current epoch number (set externally by the training loop or
                Lightning's ``set_epoch`` hook if using DDP).
            num_replicas: Total number of DDP ranks (1 = single-process).
            rank: This rank's index within ``[0, num_replicas)``.
        """
        if chunk_size == 0 or chunk_size < -1:
            raise ValueError(
                "chunk_size must be -1 (global shuffle) or a positive integer, "
                f"got {chunk_size}"
            )
        self.dataset_size = dataset_size
        self.chunk_size = chunk_size
        self.seed = seed if seed is not None else 0
        self.epoch = epoch
        self.num_replicas = max(1, num_replicas)
        self.rank = rank

    def set_epoch(self, epoch: int) -> None:
        """Update the epoch counter so the next iteration produces a fresh shuffle.

        Args:
            epoch: New epoch index.
        """
        self.epoch = epoch

    def __len__(self) -> int:
        # Floor division ensures all ranks yield the same number of indices;
        # the last (dataset_size % num_replicas) samples are dropped, consistent
        # with drop_last=True on the DataLoader.
        return self.dataset_size // self.num_replicas

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)

        if self.dataset_size == 0:
            return
        effective_chunk_size = (
            self.dataset_size if self.chunk_size == -1 else self.chunk_size
        )
        # Build chunk start positions and shuffle their order
        starts = np.arange(0, self.dataset_size, effective_chunk_size)
        rng.shuffle(starts)

        per_rank = self.dataset_size // self.num_replicas
        yielded = 0
        global_idx = 0

        for start in starts:
            end = min(start + effective_chunk_size, self.dataset_size)
            chunk = np.arange(start, end)
            rng.shuffle(chunk)
            for idx in chunk.tolist():
                if global_idx % self.num_replicas == self.rank:
                    if yielded >= per_rank:
                        return
                    yield idx
                    yielded += 1
                global_idx += 1


def _build_line_offsets(path: Path) -> np.ndarray:
    """Scan a text file and return the byte offset of every non-empty line.

    The scan is a single sequential read (O(N) in file size) and is performed
    once at dataset construction time. Workers then use the returned array to
    seek directly to any line without loading the whole file into memory.

    Args:
        path: Path to the text file (one molecule per line).

    Returns:
        1-D int64 array of byte offsets, one entry per non-empty line.
    """
    offsets: list[int] = []
    with open(path, "rb") as f:
        pos = 0
        for raw_line in f:
            if raw_line.strip():
                offsets.append(pos)
            pos += len(raw_line)
    return np.array(offsets, dtype=np.int64)


class LineOffsetDataset(MolecularDataset):
    """Memory-efficient dataset that indexes a large .smi file by byte offsets.

    Instead of loading all molecular strings into a Python list, this class
    stores a compact array of byte offsets (8 bytes per line) and reads each
    line on demand via ``seek()``.  For a 50M-molecule file this reduces
    startup RAM from ~10 GB to ~400 MB.

    Each DataLoader worker opens its own file handle stored in
    ``threading.local`` so concurrent reads are safe and independent.
    """

    def __init__(
        self,
        path: str | Path,
        tokenizer: MolecularTokenizer,
        max_length: int = 512,
        apply_modifiers: bool = False,
        convert_from_smiles: bool = False,
    ):
        """
        Args:
            path: Path to the .smi file (one molecule per line).
            tokenizer: Trained MolecularTokenizer instance.
            max_length: Maximum sequence length including special tokens.
            apply_modifiers: Whether to apply stochastic augmentation.
            convert_from_smiles: Convert SMILES to the tokenizer representation.
        """
        super().__init__(
            strings=[],
            tokenizer=tokenizer,
            max_length=max_length,
            apply_modifiers=apply_modifiers,
            convert_from_smiles=convert_from_smiles,
        )
        self._path = Path(path)
        logger.info("Building line offset index for %s …", self._path)
        self._offsets = _build_line_offsets(self._path)
        logger.info("Index built: %d molecules", len(self._offsets))
        self._local = threading.local()

    def __len__(self) -> int:
        return len(self._offsets)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return self._encode(self._read_line(idx))

    def _read_line(self, idx: int) -> str:
        """Read a single line from the file using a per-worker file handle.

        Args:
            idx: Index into the offset table.

        Returns:
            Stripped molecular string at that position.
        """
        if not hasattr(self._local, "file"):
            self._local.file = open(self._path, "rb")  # noqa: SIM115
        self._local.file.seek(int(self._offsets[idx]))
        return self._local.file.readline().decode("utf-8").strip()


class PreTokenizedDataset(Dataset):
    """Dataset backed by a pre-tokenized ``numpy.memmap`` binary cache.

    Created by ``scripts/data_preparation/pretokenize.py``.  Each row of the
    memmap stores one already-padded token-ID sequence of length ``max_length``
    (dtype ``int16``).  An optional ``k_enumerations`` parameter allows storing
    K random enumerations per molecule as consecutive rows; ``__getitem__``
    randomly picks one row per molecule so augmentation still happens at
    training time without any CPU tokenization overhead.

    ``__getitem__`` is a single ``memmap`` slice followed by ``torch.from_numpy``
    — no RDKit, no tokenizer, no regex.
    """

    def __init__(
        self,
        memmap_path: str | Path,
        offsets_path: str | Path,
        k_enumerations: int = 1,
        pad_token_id: int = 0,
    ):
        """
        Args:
            memmap_path: Path to the ``int16`` numpy memmap file written by
                ``pretokenize.py``.  Shape ``(N_rows, max_length)``.
            offsets_path: Path to the ``int64`` ``.npy`` file that maps
                molecule index → first memmap row for that molecule.
            k_enumerations: Number of random enumerations stored per molecule.
                Must match the value used during pre-tokenization.
            pad_token_id: Token ID used for padding, stripped from output sequences.
        """
        self._memmap_path = Path(memmap_path)
        offsets = np.load(offsets_path)
        self._offsets: np.ndarray = offsets.astype(np.int64)
        self._k = max(1, k_enumerations)
        self.pad_token_id = pad_token_id

        # Read shape from the stored metadata sidecar (same stem, .shape.npy)
        shape_path = self._memmap_path.with_suffix(".shape.npy")
        if shape_path.exists():
            shape = tuple(int(x) for x in np.load(shape_path))
        else:
            # Fall back: infer total rows from offsets
            n_rows = int(self._offsets[-1]) + self._k if len(self._offsets) else 0
            shape = (n_rows, 512)

        self._data = np.memmap(self._memmap_path, dtype=np.int16, mode="r", shape=shape)
        self._max_length = shape[1]
        # Lazily created per-worker RNG (thread-local, seeded once per worker).
        # Using threading.local avoids allocating a new Generator on every
        # __getitem__ call, which would be O(N * batch_size) allocations per epoch.
        self._rng_local = threading.local()
        logger.info(
            "PreTokenizedDataset: %d molecules, %d enumerations each, seq_len=%d",
            len(self._offsets),
            self._k,
            self._max_length,
        )

    def __len__(self) -> int:
        return len(self._offsets)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        """Return a single tokenized sample from the memmap, trimming padding.

        Args:
            idx: Molecule index.

        Returns:
            Dict with ``input_ids`` (long) and ``attention_mask`` (long) of variable length.
        """
        row = int(self._offsets[idx])
        if self._k > 1:
            if not hasattr(self._rng_local, "rng"):
                self._rng_local.rng = np.random.default_rng()
            row += int(self._rng_local.rng.integers(0, self._k))
        token_ids = np.array(self._data[row], dtype=np.int64)

        if len(token_ids) > 0 and token_ids[-1] == self.pad_token_id:
            # Strip trailing padding. Assumes right-padding: all pad tokens
            # are contiguous at the end of the stored row.
            non_pad_indices = np.nonzero(token_ids != self.pad_token_id)[0]
            if len(non_pad_indices) > 0:
                last_idx = non_pad_indices[-1]
                token_ids = token_ids[: last_idx + 1]
            else:
                token_ids = token_ids[:0]

        attention_mask = np.ones_like(token_ids, dtype=np.int64)
        return {
            "input_ids": torch.from_numpy(token_ids),
            "attention_mask": torch.from_numpy(attention_mask),
        }


class DynamicPadCollate:
    """Collate function that dynamically pads sequences to the batch maximum length."""

    def __init__(self, pad_token_id: int = 0):
        self.pad_token_id = pad_token_id

    def __call__(self, batch: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
        global _collate_debug_logged
        if _ddp_flow_debug_enabled() and not _collate_debug_logged:
            _collate_debug_logged = True
            _log_ddp_flow("collate_fn batch_size=%s", len(batch))

        input_ids = torch.nn.utils.rnn.pad_sequence(
            [item["input_ids"] for item in batch],
            batch_first=True,
            padding_value=self.pad_token_id,
        )
        attention_mask = torch.nn.utils.rnn.pad_sequence(
            [item["attention_mask"] for item in batch],
            batch_first=True,
            padding_value=0,
        )
        return {"input_ids": input_ids, "attention_mask": attention_mask}


class ModdedGPTLightning(pl.LightningModule):
    """
    PyTorch Lightning wrapper for Modded GPT model.
    """

    MANGO_TRAINING_STATE_KEY = "mango_training_state"
    MANGO_TRAINING_STATE_VERSION = 2
    _SCHEDULE_FIELDS = (
        "max_steps",
        "cooldown_frac",
        "post_cooldown_steps",
        "muon_warmup_steps",
        "muon_cooldown_steps",
        "momentum_min",
        "momentum_max",
        "accumulate_grad_batches",
    )
    _OPTIMIZER_FIELDS = (
        "learning_rate",
        "muon_learning_rate",
        "adam_lm_head_lr_multiplier",
        "adam_scalar_lr_multiplier",
        "adam_embedding_lr_multiplier",
        "betas",
        "adam_eps",
        "adam_weight_decay",
        "muon_weight_decay",
    )

    def __init__(
        self,
        vocab_size: int,
        num_heads: int = 6,
        head_dim: int = 128,
        model_dim: int = 768,
        max_seq_len: int = 512,
        learning_rate: float = 0.008,
        muon_learning_rate: float = 0.03,
        adam_lm_head_lr_multiplier: float = 1.0,
        adam_scalar_lr_multiplier: float = 5.0,
        adam_embedding_lr_multiplier: float = 75.0,
        muon_weight_decay: float = 0.01,
        adam_weight_decay: float = 0.0,
        betas: tuple[float, float] = (0.65, 0.95),
        adam_eps: float = 1e-8,
        weight_decay: float | None = None,  # Deprecated alias for muon_weight_decay
        max_steps: int = 10000,
        cooldown_frac: float = 0.5,
        post_cooldown_steps: int = 0,
        muon_warmup_steps: int = 300,
        muon_cooldown_steps: int = 50,
        momentum_min: float = 0.85,
        momentum_max: float = 0.95,
        pad_token_id: int = 0,
        use_fp8: bool = False,
        accumulate_grad_batches: int = 1,
        compile: bool = False,
        compile_mode: str = "default",
        gradient_checkpointing: bool = False,
    ):
        super().__init__()
        self.save_hyperparameters()

        # Enable manual optimization for alternating optimizer steps
        self.automatic_optimization = False

        self.model = GPT(
            vocab_size=vocab_size,
            num_heads=num_heads,
            head_dim=head_dim,
            model_dim=model_dim,
            max_seq_len=max_seq_len,
            use_fp8=use_fp8,
            device=self.device if torch.cuda.is_available() else torch.device("cpu"),
            pad_token_id=pad_token_id,
            gradient_checkpointing=gradient_checkpointing,
        )

        for param in self.model.embed.parameters():
            param.lr_mul = adam_embedding_lr_multiplier
        for param in self.model.value_embeds.parameters():
            param.lr_mul = adam_embedding_lr_multiplier
        self.model.lm_head.weight.lr_mul = adam_lm_head_lr_multiplier
        self.model.scalars.lr_mul = adam_scalar_lr_multiplier

        # Convert model to bfloat16
        for m in self.model.modules():
            if isinstance(m, torch.nn.Embedding | torch.nn.Linear):
                m.to(torch.bfloat16)

        if compile:
            self.model = torch.compile(self.model, mode=compile_mode, dynamic=True)

        if weight_decay is not None:
            muon_weight_decay = weight_decay

        self.pad_token_id = pad_token_id
        self.learning_rate = learning_rate
        self.muon_learning_rate = muon_learning_rate
        self.adam_lm_head_lr_multiplier = adam_lm_head_lr_multiplier
        self.adam_scalar_lr_multiplier = adam_scalar_lr_multiplier
        self.adam_embedding_lr_multiplier = adam_embedding_lr_multiplier
        self.muon_weight_decay = muon_weight_decay
        self.adam_weight_decay = adam_weight_decay
        # Keep attribute name used by older call sites / tests.
        self.weight_decay = muon_weight_decay
        self.betas = (float(betas[0]), float(betas[1]))
        self.adam_eps = float(adam_eps)
        self.max_steps = max_steps
        self.cooldown_frac = cooldown_frac
        self.post_cooldown_steps = post_cooldown_steps
        self.muon_warmup_steps = muon_warmup_steps
        self.muon_cooldown_steps = muon_cooldown_steps
        self.momentum_min = momentum_min
        self.momentum_max = momentum_max
        self.accumulate_grad_batches = max(1, accumulate_grad_batches)
        self._optimization_step = 0
        self._saw_nonfinite_since_last_sync = False
        # Set by train_from_config before fit() for legacy checkpoint handling.
        self._legacy_optimizer_update_step: int | None = None
        self._allow_missing_training_state: bool = False

    def _schedule_snapshot(self) -> dict[str, Any]:
        """Return schedule-critical hyperparameters for checkpoint validation."""
        return {field: getattr(self, field) for field in self._SCHEDULE_FIELDS}

    def _optimizer_snapshot(self) -> dict[str, Any]:
        """Return optimizer-critical hyperparameters for checkpoint validation."""
        snapshot: dict[str, Any] = {}
        for field in self._OPTIMIZER_FIELDS:
            value = getattr(self, field)
            if field == "betas":
                snapshot[field] = (float(value[0]), float(value[1]))
            else:
                snapshot[field] = value
        return snapshot

    @staticmethod
    def _mismatch_details(
        saved: dict[str, Any], current: dict[str, Any], fields: tuple[str, ...]
    ) -> dict[str, tuple[Any, Any]]:
        mismatches: dict[str, tuple[Any, Any]] = {}
        for key in fields:
            if key not in saved:
                continue
            saved_val = saved[key]
            current_val = current[key]
            if key == "betas":
                saved_cmp = (float(saved_val[0]), float(saved_val[1]))
                current_cmp = (float(current_val[0]), float(current_val[1]))
                if saved_cmp != current_cmp:
                    mismatches[key] = (saved_cmp, current_cmp)
                continue
            if isinstance(saved_val, (float, int)) and isinstance(
                current_val, (float, int)
            ):
                if abs(float(saved_val) - float(current_val)) >= 1e-12:
                    mismatches[key] = (saved_val, current_val)
                continue
            if saved_val != current_val:
                mismatches[key] = (saved_val, current_val)
        return mismatches

    def on_save_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        """Persist MANGO optimization step, schedule, and optimizer parameters."""
        checkpoint[self.MANGO_TRAINING_STATE_KEY] = {
            "version": self.MANGO_TRAINING_STATE_VERSION,
            "optimizer_update_step": self._optimization_step,
            "schedule": self._schedule_snapshot(),
            "optimizer": self._optimizer_snapshot(),
        }

    def on_load_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        """Restore MANGO optimization step; reject silent legacy resets."""
        state = checkpoint.get(self.MANGO_TRAINING_STATE_KEY, checkpoint.get("litr_training_state"))
        if state is None:
            if self._legacy_optimizer_update_step is not None:
                self._optimization_step = int(self._legacy_optimizer_update_step)
                logger.warning(
                    "Checkpoint lacks %s; using training.legacy_optimizer_update_step=%s",
                    self.MANGO_TRAINING_STATE_KEY,
                    self._optimization_step,
                )
                return
            if self._allow_missing_training_state:
                self._optimization_step = 0
                return
            raise RuntimeError(
                "Checkpoint is missing mango_training_state (optimizer_update_step). "
                "Refusing to silently restart the custom schedule at step 0. "
                "Set training.legacy_optimizer_update_step=<N> to continue the "
                "schedule, or training.weights_only_resume=true to load weights "
                "only with fresh optimizers and step 0."
            )

        version = int(state.get("version", 1))
        if version not in (1, 2):
            raise RuntimeError(
                f"Unsupported mango_training_state version {version}; "
                "supported versions are 1 and 2."
            )

        saved_schedule = state.get("schedule") or {}
        schedule_mismatches = self._mismatch_details(
            saved_schedule, self._schedule_snapshot(), self._SCHEDULE_FIELDS
        )
        if schedule_mismatches:
            details = ", ".join(
                f"{k}: checkpoint={v[0]!r} current={v[1]!r}"
                for k, v in schedule_mismatches.items()
            )
            raise RuntimeError(
                "Schedule-critical hyperparameters differ from the checkpoint "
                f"({details}). Refusing to resume with a mismatched schedule."
            )

        if version >= 2:
            saved_optimizer = state.get("optimizer") or {}
            optimizer_mismatches = self._mismatch_details(
                saved_optimizer, self._optimizer_snapshot(), self._OPTIMIZER_FIELDS
            )
            if optimizer_mismatches:
                details = ", ".join(
                    f"{k}: checkpoint={v[0]!r} current={v[1]!r}"
                    for k, v in optimizer_mismatches.items()
                )
                raise RuntimeError(
                    "Optimizer hyperparameters differ from the checkpoint "
                    f"({details}). Refusing to resume with a mismatched optimizer "
                    "config (Lightning would restore optimizer state from the "
                    "checkpoint while the recorded config claimed different values)."
                )

        step = state.get("optimizer_update_step")
        if not isinstance(step, int) or step < 0:
            raise RuntimeError(f"Invalid optimizer_update_step in checkpoint: {step!r}")
        self._optimization_step = step
        logger.info("Restored optimizer_update_step=%s from checkpoint", step)

    def forward(self, input_ids: torch.Tensor, target_ids: torch.Tensor | None = None):
        """Forward pass through the model."""
        return self.model(input_ids, target_ids)

    def _prepare_batch(self, batch: dict[str, torch.Tensor]):
        """Prepare input and target sequences for language modeling."""
        input_ids = batch["input_ids"]

        # attention_mask is not passed to the model: for a causal LM with
        # right-padding the lower-triangular causal mask already prevents
        # actual tokens from attending to trailing pad positions, and the
        # loss ignores pad targets via ignore_index.
        # Shift for language modeling: input is [:-1], target is [1:]
        input_seq = input_ids[:, :-1]
        target_seq = input_ids[:, 1:]

        return input_seq, target_seq

    def _get_lr_multiplier(self, step: int) -> float:
        """Return the LR multiplier, including the post-cooldown hold."""
        if step >= self.max_steps:
            return 0.1

        x = step / self.max_steps
        if self.cooldown_frac > 0.0 and x >= 1 - self.cooldown_frac:
            w = (1 - x) / self.cooldown_frac
            return w * 1.0 + (1 - w) * 0.1
        return 1.0

    def _get_muon_momentum(self, step: int) -> float:
        """
        Get Muon momentum following the original schedule.
        Warmup phase: linearly increase from momentum_min to momentum_max
        Cooldown phase: linearly decrease from momentum_max to momentum_min
        """
        momentum_cd_start = self.max_steps - self.muon_cooldown_steps
        if step < self.muon_warmup_steps:
            # Warmup: 0 → muon_warmup_steps
            frac = min(1.0, step / self.muon_warmup_steps)  # Clamp to [0, 1]
            momentum = self.momentum_min + frac * (
                self.momentum_max - self.momentum_min
            )
        elif self.muon_cooldown_steps > 0 and step > momentum_cd_start:
            # Cooldown: momentum_cd_start → max_steps + muon_cooldown_steps
            frac = (step - momentum_cd_start) / self.muon_cooldown_steps
            frac = min(
                1.0, frac
            )  # ⚠️ CRITICAL FIX: Clamp frac to prevent going negative!
            momentum = self.momentum_max - frac * (
                self.momentum_max - self.momentum_min
            )
        else:
            # Stable phase
            momentum = self.momentum_max

        # Safety check: momentum must be in valid range
        if not (0.0 <= momentum <= 1.0):
            logger.error(
                f"Invalid momentum {momentum} at step {step}. "
                f"momentum_cd_start={momentum_cd_start}, max_steps={self.max_steps}, "
                f"muon_cooldown_steps={self.muon_cooldown_steps}, "
                f"momentum_min={self.momentum_min}, momentum_max={self.momentum_max}. "
                "Clamping to valid range."
            )
            momentum = max(self.momentum_min, min(self.momentum_max, momentum))

        return momentum

    def _sync_dist(self) -> bool:
        return bool(getattr(self.trainer, "world_size", 1) > 1)

    def _get_optimization_step(self) -> int:
        return self._optimization_step

    def _ddp_no_sync_context(self, should_sync_gradients: bool):
        if should_sync_gradients:
            return nullcontext()

        strategy = getattr(self.trainer, "strategy", None)
        wrapped_model = getattr(strategy, "model", None)
        no_sync = getattr(wrapped_model, "no_sync", None)
        if callable(no_sync):
            return no_sync()
        return nullcontext()

    def _validate_finite_loss(
        self,
        loss: torch.Tensor,
        step: int,
        *,
        should_sync_across_ranks: bool,
    ) -> None:
        local_is_finite = bool(torch.isfinite(loss).item())
        if not local_is_finite:
            self._saw_nonfinite_since_last_sync = True

        if not should_sync_across_ranks:
            return

        is_finite = torch.tensor(
            float(local_is_finite and not self._saw_nonfinite_since_last_sync),
            device=loss.device,
            dtype=torch.float32,
        )
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(is_finite, op=dist.ReduceOp.MIN)

        if is_finite.item() != 1.0:
            self.model.zero_grad(set_to_none=True)
            if self.trainer.is_global_zero:
                logger.error(
                    "Non-finite loss detected at step %s on at least one rank. "
                    "Aborting the synchronized step to avoid DDP deadlock.",
                    step,
                )
            raise RuntimeError("Non-finite loss detected across distributed ranks")
        self._saw_nonfinite_since_last_sync = False

    def _should_step_optimizers(self, batch_idx: int) -> bool:
        if self.accumulate_grad_batches == 1:
            return True

        batch_number = batch_idx + 1
        if batch_number % self.accumulate_grad_batches == 0:
            return True

        num_training_batches = getattr(self.trainer, "num_training_batches", None)
        return (
            isinstance(num_training_batches, int)
            and num_training_batches > 0
            and batch_number >= num_training_batches
        )

    def _current_accumulation_window_size(self, batch_idx: int) -> int:
        if self.accumulate_grad_batches == 1:
            return 1

        num_training_batches = getattr(self.trainer, "num_training_batches", None)
        if not isinstance(num_training_batches, int) or num_training_batches <= 0:
            return self.accumulate_grad_batches

        window_start = batch_idx - (batch_idx % self.accumulate_grad_batches)
        remaining_batches = num_training_batches - window_start
        return max(1, min(self.accumulate_grad_batches, remaining_batches))

    def _clip_active_gradients(
        self,
        opt_adam: torch.optim.Optimizer,
        opt_muon: torch.optim.Optimizer,
        *,
        is_muon_only_step: bool,
    ) -> tuple[float, bool]:
        """Clip gradients on active optimizers and return the pre-clip total norm.

        Returns:
            ``(total_norm, exceeds_clip)`` where ``exceeds_clip`` is True when
            the pre-clip L2 norm is strictly greater than the configured clip
            value. When clipping is disabled, the unclipped norm is still
            computed and ``exceeds_clip`` is always False.
        """
        optimizers = (opt_muon,) if is_muon_only_step else (opt_adam, opt_muon)
        params = [
            parameter
            for optimizer in optimizers
            for group in optimizer.param_groups
            for parameter in group["params"]
            if parameter.grad is not None
        ]
        if not params:
            return 0.0, False

        clip_val = getattr(self.trainer, "manual_gradient_clip_val", None)
        if clip_val is None:
            total_norm = torch.nn.utils.clip_grad_norm_(params, float("inf"))
            return float(total_norm), False

        total_norm = torch.nn.utils.clip_grad_norm_(params, clip_val)
        total_norm_f = float(total_norm)
        return total_norm_f, total_norm_f > float(clip_val)

    @staticmethod
    def _param_groups_by_name(
        opt_adam: torch.optim.Optimizer,
        opt_muon: torch.optim.Optimizer,
    ) -> dict[str, list[torch.nn.Parameter]]:
        """Map optimizer group names to their parameter lists."""
        groups: dict[str, list[torch.nn.Parameter]] = {}
        for optimizer in (opt_adam, opt_muon):
            for group in optimizer.param_groups:
                name = group.get("name")
                if name is None:
                    continue
                groups[str(name)] = list(group["params"])
        return groups

    @staticmethod
    def _snapshot_params(
        params: list[torch.nn.Parameter],
    ) -> list[torch.Tensor]:
        """Return detached clones of ``params`` for update-norm computation."""
        return [parameter.detach().clone() for parameter in params]

    @staticmethod
    def _group_param_norm(params: list[torch.nn.Parameter]) -> float:
        """Return the global L2 norm of a parameter group."""
        if not params:
            return 0.0
        total = torch.zeros((), device=params[0].device, dtype=torch.float32)
        for parameter in params:
            total = total + parameter.detach().float().pow(2).sum()
        return float(torch.sqrt(total))

    @staticmethod
    def _group_update_norm(
        params: list[torch.nn.Parameter],
        snapshot: list[torch.Tensor],
    ) -> float:
        """Return ``||θ_after − θ_before||_2`` for a parameter group."""
        if not params:
            return 0.0
        total = torch.zeros((), device=params[0].device, dtype=torch.float32)
        for parameter, before in zip(params, snapshot, strict=True):
            delta = parameter.detach().float() - before.float()
            total = total + delta.pow(2).sum()
        return float(torch.sqrt(total))

    def training_step(self, batch: dict[str, torch.Tensor], batch_idx: int):
        """
        Training step with manual optimization.
        Implements alternating optimizer steps:
        - Even steps: Only Muon optimizer steps
        - Odd steps: Both optimizers step
        """
        opt_adam, opt_muon = self.optimizers()

        # Get current global step
        step = self._get_optimization_step()

        # Update learning rates based on schedule (NO warmup, only cooldown)
        lr_mul = self._get_lr_multiplier(step)
        for group in opt_adam.param_groups:
            group["lr"] = group["initial_lr"] * lr_mul
        for group in opt_muon.param_groups:
            group["lr"] = group["initial_lr"] * lr_mul

        # Update Muon momentum
        momentum = self._get_muon_momentum(step)
        for group in opt_muon.param_groups:
            group["momentum"] = momentum

        is_muon_only_step = step % 2 == 0
        should_step_optimizers = self._should_step_optimizers(batch_idx)

        # Keep every parameter in the DDP graph on every step.
        # This is more stable than alternating per-optimizer parameter participation.
        with self._ddp_no_sync_context(should_step_optimizers):
            input_seq, target_seq = self._prepare_batch(batch)
            loss = self.model(input_seq, target_seq)
            self._validate_finite_loss(
                loss,
                step,
                should_sync_across_ranks=should_step_optimizers,
            )
            accumulation_window = self._current_accumulation_window_size(batch_idx)
            scaled_loss = loss / accumulation_window
            self.manual_backward(scaled_loss)

        stability_metrics: dict[str, float] = {}
        if should_step_optimizers:
            grad_norm, grad_exceeds_clip = self._clip_active_gradients(
                opt_adam,
                opt_muon,
                is_muon_only_step=is_muon_only_step,
            )
            stability_metrics["grad_norm"] = grad_norm
            stability_metrics["grad_norm_exceeds_clip"] = (
                1.0 if grad_exceeds_clip else 0.0
            )

            groups_by_name = self._param_groups_by_name(opt_adam, opt_muon)
            active_names = (
                ("muon",) if is_muon_only_step else tuple(groups_by_name.keys())
            )
            snapshots = {
                name: self._snapshot_params(groups_by_name[name])
                for name in active_names
                if name in groups_by_name
            }

            # Optimizer steps following original pattern:
            # Even steps: only Muon steps
            # Odd steps: both optimizers step
            if is_muon_only_step:
                opt_muon.step()
                opt_muon.zero_grad()
                opt_adam.zero_grad(set_to_none=True)
            else:
                opt_adam.step()
                opt_muon.step()
                opt_adam.zero_grad(set_to_none=True)
                opt_muon.zero_grad()
            self._optimization_step += 1

            for name, params in groups_by_name.items():
                stability_metrics[f"param_norm/{name}"] = self._group_param_norm(params)
            for name, snapshot in snapshots.items():
                stability_metrics[f"update_norm/{name}"] = self._group_update_norm(
                    groups_by_name[name], snapshot
                )

        sync_dist = self._sync_dist()
        train_loss_sync_dist = sync_dist and should_step_optimizers
        self.log(
            "train_loss",
            loss,
            prog_bar=should_step_optimizers,
            on_step=should_step_optimizers,
            on_epoch=True,
            sync_dist=train_loss_sync_dist,
        )
        if should_step_optimizers:
            lr_by_name = {
                str(group["name"]): float(group["lr"])
                for group in (*opt_adam.param_groups, *opt_muon.param_groups)
                if group.get("name") is not None
            }
            lm_head_lr = lr_by_name.get("lm_head", opt_adam.param_groups[0]["lr"])

            log_kwargs = {
                "on_step": True,
                "on_epoch": False,
                "rank_zero_only": True,
            }
            self.log("lr", lm_head_lr, prog_bar=True, **log_kwargs)
            self.log("muon_momentum", momentum, prog_bar=False, **log_kwargs)
            self.log(
                "epoch",
                float(self.current_epoch),
                prog_bar=False,
                **log_kwargs,
            )
            for name, lr_value in lr_by_name.items():
                self.log(f"lr/{name}", lr_value, prog_bar=False, **log_kwargs)

            loss_parity_key = (
                "train_loss_even" if is_muon_only_step else "train_loss_odd"
            )
            self.log(
                loss_parity_key,
                loss,
                prog_bar=False,
                on_step=True,
                on_epoch=False,
                sync_dist=train_loss_sync_dist,
            )

            for metric_name, metric_value in stability_metrics.items():
                self.log(metric_name, metric_value, prog_bar=False, **log_kwargs)

        return loss

    def on_train_epoch_start(self) -> None:
        """Advance the ChunkShuffleSampler epoch counter at the start of each epoch.

        This ensures a different chunk permutation is used every epoch. The
        sampler is accessed through the trainer's train dataloader if it is an
        instance of ChunkShuffleSampler.
        """
        try:
            sampler = self.trainer.train_dataloader.sampler
            if isinstance(sampler, ChunkShuffleSampler):
                sampler.set_epoch(self.current_epoch)
        except AttributeError:
            pass

    def validation_step(self, batch: dict[str, torch.Tensor], batch_idx: int):
        """Validation step."""
        input_seq, target_seq = self._prepare_batch(batch)
        loss = self.model(input_seq, target_seq)

        self.log(
            "val_loss",
            loss,
            prog_bar=True,
            on_step=False,
            on_epoch=True,
            sync_dist=self._sync_dist(),
        )

        return loss

    @staticmethod
    def _named_adam_group(
        name: str,
        params: list[torch.nn.Parameter],
        base_lr: float,
    ) -> dict[str, Any]:
        """Build a single named Adam param group with ``lr_mul``-scaled LR.

        All parameters in ``params`` are expected to share the same ``lr_mul``.
        The group base learning rate is ``base_lr * lr_mul`` (default mul 1.0).

        Args:
            name: Stable group label used for LR / norm logging.
            params: Parameters belonging to this group.
            base_lr: Unscaled Adam base learning rate.

        Returns:
            Param-group dict with ``name``, ``params``, and ``lr`` keys.
        """
        if not params:
            raise ValueError(f"Adam group '{name}' must contain at least one parameter")

        lr_muls = {float(getattr(param, "lr_mul", 1.0)) for param in params}
        if len(lr_muls) != 1:
            raise ValueError(
                f"Adam group '{name}' has mixed lr_mul values: {sorted(lr_muls)}"
            )
        lr_mul = next(iter(lr_muls))
        return {"name": name, "params": params, "lr": base_lr * lr_mul}

    @staticmethod
    def _build_lr_mul_param_groups(
        params: list[torch.nn.Parameter],
        base_lr: float,
        *,
        name: str | None = None,
    ) -> list[dict[str, Any]]:
        """Group parameters by their per-parameter ``lr_mul`` attribute.

        Each distinct ``lr_mul`` value becomes its own param group whose base
        learning rate is ``base_lr * lr_mul``. Parameters without an ``lr_mul``
        attribute default to a multiplier of 1.0. Groups are sorted by
        multiplier ascending so the ``lr_mul == 1.0`` group stays at a stable
        position (index 0 when present).

        Args:
            params: Parameters destined for a single optimizer.
            base_lr: Unscaled base learning rate.
            name: Optional name stamped onto every returned group.

        Returns:
            List of param-group dicts, each with ``params`` and ``lr`` keys.
        """
        groups: dict[float, list[torch.nn.Parameter]] = {}
        for param in params:
            lr_mul = float(getattr(param, "lr_mul", 1.0))
            groups.setdefault(lr_mul, []).append(param)

        result: list[dict[str, Any]] = []
        for lr_mul, grouped_params in sorted(groups.items()):
            group: dict[str, Any] = {
                "params": grouped_params,
                "lr": base_lr * lr_mul,
            }
            if name is not None:
                group["name"] = name
            result.append(group)
        return result

    def configure_optimizers(self):
        """
        Configure optimizers without schedulers.
        Scheduling is done manually in training_step to match original implementation.
        """
        # Separate parameters for different optimizers
        hidden_matrix_params = [
            p
            for n, p in self.model.blocks.named_parameters()
            if p.ndim >= 2 and "embed" not in n and "gate" not in n
        ]
        embed_params = [p for n, p in self.model.named_parameters() if "embed" in n]
        scalar_params = [p for p in self.model.parameters() if p.ndim < 2]
        head_params = [self.model.lm_head.weight]
        gate_params = [p for n, p in self.model.named_parameters() if "gate" in n]

        # Adam for embeddings, scalars, and head.
        # weight_decay=0.0: embeddings and scalar gains should not be L2-decayed.
        # AdamW has no per-parameter lr support, so parameters carrying a
        # custom ``lr_mul`` (set on the model, e.g. 75x for embeddings, 5x for
        # scalars) are split into separate named param groups with a pre-scaled
        # base lr. The manual cooldown scheduler in ``training_step`` then
        # applies the global schedule multiplier on top via each group's
        # ``initial_lr``.
        adam_param_groups = [
            self._named_adam_group("lm_head", head_params, self.learning_rate),
            self._named_adam_group("scalars", scalar_params, self.learning_rate),
            self._named_adam_group("embeddings", embed_params, self.learning_rate),
        ]
        optimizer_adam = torch.optim.AdamW(
            adam_param_groups,
            lr=self.learning_rate,
            betas=self.betas,
            eps=self.adam_eps,
            weight_decay=self.adam_weight_decay,
        )

        # NorMuon for hidden matrices and gates.
        optimizer_muon = SimplifiedNorMuon(
            [
                {
                    "name": "muon",
                    "params": hidden_matrix_params + gate_params,
                    "lr": self.muon_learning_rate,
                }
            ],
            lr=self.muon_learning_rate,
            momentum=0.95,
            beta2=0.95,
            weight_decay=self.muon_weight_decay,
            use_compiled_polar=bool(self.hparams.compile),
        )

        # Store initial learning rates for manual scheduling
        for group in optimizer_adam.param_groups:
            group["initial_lr"] = group["lr"]
        for group in optimizer_muon.param_groups:
            group["initial_lr"] = group["lr"]

        return [optimizer_adam, optimizer_muon]

    def generate(
        self,
        tokenizer: MolecularTokenizer,
        prompt: str = "",
        max_new_tokens: int = 128,
        temperature: float = 1.0,
        top_k: int | None = None,
        return_smiles: bool = True,
    ) -> str:
        """
        Generate molecular string from a prompt.

        Args:
            tokenizer: Tokenizer instance
            prompt: Starting string (can be empty)
            max_new_tokens: Maximum number of tokens to generate
            temperature: Sampling temperature
            top_k: If set, only sample from top k tokens
            return_smiles: If True, converts output to SMILES (default).
                If False, returns native representation (SMILES/SELFIES/AIS)

        Returns:
            Generated SMILES string (if return_smiles=True) or native representation string
        """
        self.model.eval()

        # Encode prompt
        if prompt:
            token_ids = tokenizer.encode(prompt, add_special_tokens=True)
        else:
            token_ids = [tokenizer.bos_token_id]

        input_ids = (
            torch.tensor(token_ids, dtype=torch.long).unsqueeze(0).to(self.device)
        )

        with torch.no_grad():
            for _ in range(max_new_tokens):
                # Truncate if needed
                if input_ids.size(1) > self.model.max_seq_len:
                    input_ids = input_ids[:, -self.model.max_seq_len :]

                # Get logits
                logits = self.model(input_ids)
                logits = logits[:, -1, :] / temperature

                # Apply top-k filtering
                if top_k is not None:
                    v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                    logits[logits < v[:, [-1]]] = -float("Inf")

                # Sample
                probs = F.softmax(logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)

                # Stop if EOS token
                if next_token.item() == tokenizer.eos_token_id:
                    break

                input_ids = torch.cat([input_ids, next_token], dim=1)

        # Decode
        generated_ids = input_ids[0].tolist()
        generated_string = tokenizer.decode(generated_ids, skip_special_tokens=True)

        # Convert to SMILES if requested
        if return_smiles:
            try:
                generated_string = tokenizer.representation.convert_to_smiles(
                    generated_string
                )
            except Exception:
                # If conversion fails, return empty string (invalid molecule)
                generated_string = ""

        return generated_string

    def generate_batch(
        self,
        tokenizer: MolecularTokenizer,
        batch_size: int = 32,
        prompts: list[str] | None = None,
        max_new_tokens: int = 128,
        temperature: float = 1.0,
        top_k: int | None = None,
        return_smiles: bool = True,
    ) -> list[str]:
        """
        Generate multiple molecular strings in parallel for efficiency.

        Args:
            tokenizer: Tokenizer instance
            batch_size: Number of molecules to generate (ignored if prompts provided)
            prompts: Optional list of starting strings. If None, generates from scratch
            max_new_tokens: Maximum number of tokens to generate per sequence
            temperature: Sampling temperature
            top_k: If set, only sample from top k tokens
            return_smiles: If True, converts output to SMILES (default).
                If False, returns native representation (SMILES/SELFIES/AIS)

        Returns:
            List of generated SMILES strings (if return_smiles=True) or native representation strings
        """
        self.model.eval()

        # Prepare initial token sequences
        if prompts is not None:
            batch_size = len(prompts)
            token_sequences = [
                tokenizer.encode(prompt, add_special_tokens=True)
                if prompt
                else [tokenizer.bos_token_id]
                for prompt in prompts
            ]
        else:
            token_sequences = [[tokenizer.bos_token_id] for _ in range(batch_size)]

        # Track which sequences are still active (not finished)
        active_mask = torch.ones(batch_size, dtype=torch.bool, device=self.device)

        # Convert to tensors with padding
        max_len = max(len(seq) for seq in token_sequences)
        input_ids = torch.full(
            (batch_size, max_len),
            tokenizer.pad_token_id,
            dtype=torch.long,
            device=self.device,
        )

        for i, seq in enumerate(token_sequences):
            input_ids[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)

        with torch.no_grad():
            for _ in range(max_new_tokens):
                # Stop if all sequences are finished
                if not active_mask.any():
                    break

                # Truncate if needed
                if input_ids.size(1) > self.model.max_seq_len:
                    input_ids = input_ids[:, -self.model.max_seq_len :]

                # Get logits for all sequences
                logits = self.model(input_ids)
                logits = logits[:, -1, :] / temperature

                # Apply top-k filtering
                if top_k is not None:
                    v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                    logits[logits < v[:, [-1]]] = -float("Inf")

                # Sample next tokens
                probs = F.softmax(logits, dim=-1)
                next_tokens = torch.multinomial(probs, num_samples=1)

                # Mark sequences that hit EOS
                eos_mask = next_tokens.squeeze(-1) == tokenizer.eos_token_id
                active_mask &= ~eos_mask

                # For finished sequences, use pad token instead
                next_tokens[~active_mask] = tokenizer.pad_token_id

                # Append new tokens
                input_ids = torch.cat([input_ids, next_tokens], dim=1)

        # Decode all sequences
        generated_strings = []
        for i in range(batch_size):
            token_ids = input_ids[i].tolist()
            string = tokenizer.decode(token_ids, skip_special_tokens=True)

            # Convert to SMILES if requested
            if return_smiles:
                try:
                    string = tokenizer.representation.convert_to_smiles(string)
                except Exception:
                    # If conversion fails, return empty string (invalid molecule)
                    string = ""

            generated_strings.append(string)

        return generated_strings


def train_from_config(
    config: Config,
    tokenizer: MolecularTokenizer,
    train_strings: list[str] | None = None,
    val_strings: list[str] | None = None,
    train_data_path: str | Path | None = None,
    resolved_config_dir: str | Path | None = None,
):
    """Train the Modded GPT model using a Config object.

    Exactly one of ``train_strings`` or ``train_data_path`` must be supplied.
    When ``train_data_path`` is given a :class:`LineOffsetDataset` is used so
    the training file is never fully loaded into RAM.  When ``train_strings``
    is given the legacy :class:`MolecularDataset` is used (useful in tests and
    small experiments).

    Args:
        config: Complete configuration object.
        tokenizer: Trained MolecularTokenizer instance.
        train_strings: Pre-loaded list of training strings (legacy / tests).
        val_strings: List of validation molecular strings (always in-memory).
        train_data_path: Path to the training .smi file; preferred for large
            datasets as it avoids loading all strings into RAM.
        resolved_config_dir: Optional directory containing the run's resolved
            config artifacts. Automatic scheduler resolution refreshes them
            before model construction.

    Returns:
        model: Trained model.
        trainer: PyTorch Lightning trainer.

    Raises:
        ValueError: If neither or both of ``train_strings``/``train_data_path``
            are supplied.
    """
    if train_strings is None and train_data_path is None:
        raise ValueError("Provide exactly one of 'train_strings' or 'train_data_path'.")
    if train_strings is not None and train_data_path is not None:
        raise ValueError(
            "Provide exactly one of 'train_strings' or 'train_data_path', not both."
        )
    # Set up logging to file and console
    run_log_dir = f"{config.training.output_dir}/logs"
    setup_logging(
        output_dir=run_log_dir,
        log_level=logging.INFO,
    )
    _default_single_node_master_addr(config)

    logger.info("Starting training setup")

    seed = config.seed
    if seed is None and _uses_multiple_processes(config):
        seed = 42
        logger.info(
            "No seed configured for multi-process training; using deterministic seed %s",
            seed,
        )

    if seed is not None:
        pl.seed_everything(seed)
        logger.info("Random seed set to %s", seed)

    # Determine if we should apply modifiers (only if modifiers list is non-empty)
    apply_modifiers = bool(config.data.modifiers)

    # Determine if we need to convert from SMILES
    source_format = getattr(config.data, "source_format", "smiles")
    convert_from_smiles = (
        source_format == "smiles" and tokenizer.representation.name != "smiles"
    )

    if convert_from_smiles:
        logger.info(
            f"Data is in SMILES format, will convert to {tokenizer.representation.name} on-the-fly"
        )

    # Create datasets — prefer PreTokenizedDataset when a binary cache is
    # available (zero CPU tokenization at training time).  Fall back to
    # LineOffsetDataset for file-based on-the-fly tokenization, or to the
    # in-memory MolecularDataset for tests / small experiments.
    pretokenized_path = getattr(config.data, "pretokenized_path", None)
    if pretokenized_path is not None:
        offsets_path = Path(pretokenized_path).with_suffix(".offsets.npy")
        k_enum = getattr(config.data, "pretokenized_k_enumerations", 1)
        logger.info("Using PreTokenizedDataset from %s", pretokenized_path)
        train_dataset: Dataset = PreTokenizedDataset(
            memmap_path=pretokenized_path,
            offsets_path=offsets_path,
            k_enumerations=k_enum,
            pad_token_id=tokenizer.pad_token_id,
        )
    elif train_data_path is not None:
        train_dataset = LineOffsetDataset(
            path=train_data_path,
            tokenizer=tokenizer,
            max_length=config.data.max_length,
            apply_modifiers=apply_modifiers,
            convert_from_smiles=convert_from_smiles,
        )
    else:
        train_dataset = MolecularDataset(
            train_strings,  # type: ignore[arg-type]
            tokenizer,
            config.data.max_length,
            apply_modifiers,
            convert_from_smiles,
        )

    val_dataset = MolecularDataset(
        val_strings if val_strings is not None else [],
        tokenizer,
        config.data.max_length,
        False,  # No augmentation for validation
        convert_from_smiles,
    )

    # Create dataloaders.
    # We set use_distributed_sampler=False on the trainer so Lightning never
    # wraps our sampler in DistributedSamplerWrapper (which would materialise
    # all N indices into a Python list, ~1.4 GB at 50M, defeating the P0
    # memory goal).  Instead ChunkShuffleSampler handles sharding itself via
    # num_replicas / rank.
    world_size = _resolve_world_size(config)
    process_rank = _get_process_rank()
    if len(train_dataset) < config.data.batch_size * world_size:
        raise ValueError("Training split must provide at least one full batch per process.")
    if not len(val_dataset):
        raise ValueError("Validation split must contain at least one molecule.")

    train_sampler = ChunkShuffleSampler(
        dataset_size=len(train_dataset),
        chunk_size=config.data.shuffle_chunk_size,
        seed=config.seed if config.seed is not None else 0,
        epoch=0,
        num_replicas=world_size,
        rank=process_rank,
    )
    collate_fn = DynamicPadCollate(pad_token_id=tokenizer.pad_token_id)
    has_workers = config.data.num_workers > 0
    prefetch_factor = config.data.prefetch_factor if has_workers else None
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.data.batch_size,
        sampler=train_sampler,
        num_workers=config.data.num_workers,
        collate_fn=collate_fn,
        pin_memory=True,
        drop_last=True,
        # Keep workers alive across epochs to avoid per-epoch respawn overhead
        # and to preserve per-worker file handles in LineOffsetDataset.
        persistent_workers=has_workers,
        prefetch_factor=prefetch_factor,
    )

    # Under DDP, use_distributed_sampler=False means Lightning will not inject a
    # DistributedSampler on the val loader either.  We shard it manually so
    # every rank evaluates a distinct subset (consistent with drop_last on train).
    if world_size > 1:
        from torch.utils.data import DistributedSampler

        val_sampler = DistributedSampler(
            val_dataset,
            num_replicas=world_size,
            rank=process_rank,
            shuffle=False,
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=config.data.batch_size,
            sampler=val_sampler,
            num_workers=config.data.num_workers,
            collate_fn=collate_fn,
            pin_memory=True,
            persistent_workers=has_workers,
            prefetch_factor=prefetch_factor,
        )
    else:
        val_loader = DataLoader(
            val_dataset,
            batch_size=config.data.batch_size,
            shuffle=False,
            num_workers=config.data.num_workers,
            collate_fn=collate_fn,
            pin_memory=True,
            persistent_workers=has_workers,
            prefetch_factor=prefetch_factor,
        )

    accumulate_grad_batches = _resolve_accumulate_grad_batches(config)
    config.training.resolved_accumulate_grad_batches = accumulate_grad_batches

    scheduler_resolution = _resolve_scheduler_steps(
        config,
        num_training_batches=len(train_loader),
        accumulate_grad_batches=accumulate_grad_batches,
    )
    if scheduler_resolution is not None:
        logger.info(
            "Resolved automatic scheduler: batches/epoch=%s updates/epoch=%s "
            "total_steps=%s schedule_steps=%s post_cooldown_steps=%s "
            "Muon warmup=%s Muon cooldown=%s",
            scheduler_resolution["num_training_batches"],
            scheduler_resolution["updates_per_epoch"],
            scheduler_resolution["total_training_steps"],
            scheduler_resolution["max_steps"],
            scheduler_resolution["post_cooldown_steps"],
            scheduler_resolution["muon_warmup_steps"],
            scheduler_resolution["muon_cooldown_steps"],
        )
        if resolved_config_dir is not None and _is_global_zero_process():
            config_dir = Path(resolved_config_dir)
            save_config(config, str(config_dir / "config.resolved.yaml"))
            compatibility_config = config_dir / "config.yaml"
            if compatibility_config.is_file():
                save_config(config, str(compatibility_config))
            logger.info(
                "Automatic scheduler resolution saved to %s",
                config_dir / "config.resolved.yaml",
            )

    if not isinstance(config.scheduler.max_steps, int):
        raise RuntimeError("Scheduler max_steps was not resolved to an integer.")
    if config.scheduler.muon_warmup_steps is None:
        raise RuntimeError("Muon warmup steps were not resolved.")
    if config.scheduler.muon_cooldown_steps is None:
        raise RuntimeError("Muon cooldown steps were not resolved.")

    # Create model
    model = ModdedGPTLightning(
        vocab_size=tokenizer.vocab_size,
        num_heads=config.model.num_heads,
        head_dim=config.model.head_dim,
        model_dim=config.model.model_dim,
        max_seq_len=config.data.max_length,
        learning_rate=config.optimizer.learning_rate,
        muon_learning_rate=config.optimizer.muon_learning_rate,
        adam_lm_head_lr_multiplier=config.optimizer.adam_lm_head_lr_multiplier,
        adam_scalar_lr_multiplier=config.optimizer.adam_scalar_lr_multiplier,
        adam_embedding_lr_multiplier=config.optimizer.adam_embedding_lr_multiplier,
        muon_weight_decay=config.optimizer.muon_weight_decay,
        adam_weight_decay=config.optimizer.adam_weight_decay,
        betas=tuple(config.optimizer.betas),
        adam_eps=config.optimizer.adam_eps,
        max_steps=config.scheduler.max_steps,
        cooldown_frac=config.scheduler.cooldown_frac,
        post_cooldown_steps=config.scheduler.post_cooldown_steps,
        muon_warmup_steps=config.scheduler.muon_warmup_steps,
        muon_cooldown_steps=config.scheduler.muon_cooldown_steps,
        momentum_min=config.scheduler.momentum_min,
        momentum_max=config.scheduler.momentum_max,
        pad_token_id=tokenizer.pad_token_id,
        use_fp8=config.model.use_fp8,
        accumulate_grad_batches=accumulate_grad_batches,
        compile=config.model.compile,
        compile_mode=config.model.compile_mode,
        gradient_checkpointing=config.model.gradient_checkpointing,
    )
    model._legacy_optimizer_update_step = config.training.legacy_optimizer_update_step
    model._allow_missing_training_state = bool(config.training.weights_only_resume)

    # Create callbacks
    callbacks = []

    # Checkpoint callback
    if config.training.save_checkpoint:
        checkpoint_callback = ModelCheckpoint(
            dirpath=f"{config.training.output_dir}/checkpoints",
            filename="modded-gpt-{epoch:02d}-{step}-{val_loss:.5f}",
            save_top_k=1,
            save_last=True,
            monitor="val_loss",
            mode="min",
        )
        callbacks.append(checkpoint_callback)

    # Early stopping
    if config.training.early_stopping:
        early_stopping = EarlyStopping(
            monitor="val_loss",
            patience=config.training.early_stopping_patience,
            mode="min",
        )
        callbacks.append(early_stopping)

    uses_multiple_processes = _uses_multiple_processes(config)
    trainer_logger: TensorBoardLogger | bool
    if uses_multiple_processes:
        trainer_logger = False
    else:
        trainer_logger = TensorBoardLogger(
            f"{config.training.output_dir}/logs",
            name="",
            default_hp_metric=False,
        )

    if trainer_logger is not False:
        lr_monitor = LearningRateMonitor(logging_interval="step")
        callbacks.append(lr_monitor)

    if _ddp_flow_debug_enabled():
        callbacks.append(DDPFlowDebugCallback())

    num_sanity_val_steps = 0 if uses_multiple_processes else 2
    trainer_strategy_name = _resolve_trainer_strategy(config)
    trainer_strategy = _build_trainer_strategy(config)
    trainer_devices = _resolve_trainer_devices(config)
    trainer_plugins = _resolve_trainer_plugins(config)
    logger.info(
        "Trainer runtime: strategy=%s devices=%s requested_devices=%s num_nodes=%s accumulate_grad_batches=%s sanity_val_steps=%s logger=%s world_size=%s plugins=%s",
        trainer_strategy_name,
        trainer_devices,
        config.training.devices,
        config.training.num_nodes,
        accumulate_grad_batches,
        num_sanity_val_steps,
        "disabled" if trainer_logger is False else "tensorboard",
        _resolve_world_size(config),
        "lightning_env" if trainer_plugins else "default",
    )

    # Create trainer
    # Note: gradient_clip_val is NOT set here because we use manual optimization
    # Gradient clipping is done manually in the training_step method.
    # use_distributed_sampler=False: ChunkShuffleSampler shards internally, so
    # Lightning must not wrap it in DistributedSamplerWrapper (which materialises
    # all N indices into a Python list, negating the memory goal).
    trainer = MANGOTrainer(
        max_epochs=config.training.num_epochs,
        num_nodes=config.training.num_nodes,
        accelerator=config.training.accelerator,
        devices=trainer_devices,
        strategy=trainer_strategy,
        precision=config.training.precision,
        callbacks=callbacks,
        enable_checkpointing=config.training.save_checkpoint,
        logger=trainer_logger,
        plugins=trainer_plugins,
        default_root_dir=config.training.output_dir,
        log_every_n_steps=config.training.log_every_n_steps,
        val_check_interval=config.training.val_check_interval,
        num_sanity_val_steps=num_sanity_val_steps,
        use_distributed_sampler=False,
    )

    # Store gradient clipping value with a custom name (to avoid Lightning's validator)
    trainer.manual_gradient_clip_val = config.training.gradient_clip_val

    resume_ckpt = config.training.resume_ckpt
    if resume_ckpt and config.training.weights_only_resume:
        logger.info(
            "Loading weights only from %s (fresh optimizers, step 0)", resume_ckpt
        )
        _load_weights_only_checkpoint(
            model,
            resume_ckpt,
            allow_partial_weights=config.training.allow_partial_weights,
        )
        resume_ckpt = None
    elif resume_ckpt:
        logger.info("Resuming training from checkpoint %s", resume_ckpt)

    # Train
    logger.info("Start training")
    trainer.fit(model, train_loader, val_loader, ckpt_path=resume_ckpt)

    return model, trainer


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Pretrain a MANGO molecular transformer prior from a YAML configuration",
        epilog="""
Examples:
  # Train with config file
  uv run mango-pretrain --config examples/pretrain/basic.yaml

  # Train with config file and overrides
  uv run mango-pretrain --config examples/pretrain/basic.yaml \\
      data.batch_size=128 model.model_dim=768 training.num_epochs=5

  # Create default config file
  uv run mango-pretrain --create_config config_example.yaml
        """,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--config", type=str, help="Path to YAML configuration file")
    parser.add_argument(
        "--ckpt",
        type=str,
        default=None,
        help="Path to Lightning checkpoint to resume (sets training.resume_ckpt)",
    )
    parser.add_argument(
        "--create_config",
        type=str,
        help="Create a default config file at specified path and exit",
    )
    parser.add_argument(
        "overrides",
        nargs="*",
        help="Config overrides in dot notation (e.g., data.batch_size=128)",
    )

    args = parser.parse_args()

    # Handle create_config
    if args.create_config:
        create_default_config(args.create_config)
        print(
            "Edit this file and run with: uv run mango-pretrain --config <path>"
        )
        sys.exit(0)

    # Set up basic console logging before config is loaded
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%H:%M:%S",
    )

    # Load config with OmegaConf (merges defaults -> file -> CLI overrides)
    overrides = list(args.overrides or [])
    if args.ckpt:
        overrides.append(f"training.resume_ckpt={args.ckpt}")

    if args.config:
        logger.info(f"Loading configuration from {args.config}")
    else:
        logger.info("No config file provided, using default configuration")

    if overrides:
        logger.info(f"Applying CLI overrides: {overrides}")

    config = load_config(path=args.config, overrides=overrides or None)

    # Validate resume paths before run-directory setup.
    try:
        _validate_resume_paths(config)
    except FileNotFoundError as exc:
        logger.error("%s", exc)
        sys.exit(1)

    # Resolve output_dir to <output_dir>/<experiment_name> and guard against
    # colliding with a previous run before anything else touches output_dir.
    try:
        _prepare_run_directory(config)
    except FileExistsError as exc:
        logger.error("%s", exc)
        sys.exit(1)

    # Validate required fields
    if not Path(config.data.train_data).exists():
        logger.error(f"Training data file not found: {config.data.train_data}")
        sys.exit(1)
    if not Path(config.data.val_data).exists():
        logger.error(f"Validation data file not found: {config.data.val_data}")
        sys.exit(1)
    if not Path(config.data.tokenizer_path).exists():
        logger.error(f"Tokenizer not found: {config.data.tokenizer_path}")
        sys.exit(1)

    # Save input config (pre-tokenizer / pre-runtime resolution).
    # Full resume must not overwrite the original experiment configs.
    is_full_resume = _is_full_resume(config)
    _write_input_config(config, is_full_resume=is_full_resume)

    # Load or create tokenizer using factory
    logger.info(f"Loading tokenizer from {config.data.tokenizer_path}")

    # Use modifiers from config (no backward compatibility with random_smiles_prob)
    modifiers_config = config.data.modifiers if config.data.modifiers else None

    tokenizer = TokenizerFactory.from_pretrained(
        path=config.data.tokenizer_path,
        modifiers_config=modifiers_config if modifiers_config else None,
    )
    validate_tokenizer_assertions(config, tokenizer)

    # Set vocab_size from tokenizer (auto-detection); mismatch is an error.
    _resolve_model_vocab_size(config, tokenizer)
    config.training.resolved_accumulate_grad_batches = _resolve_accumulate_grad_batches(
        config
    )
    logger.info(f"Tokenizer loaded. vocab_size={tokenizer.vocab_size} (auto-detected)")
    logger.info(
        f"Representation: {tokenizer.representation.name}, Tokenization: {tokenizer.tokenization.name}"
    )

    # Save resolved config after tokenizer and runtime resolution.
    resolved_config_dir = None
    if not is_full_resume and _is_global_zero_process():
        resolved_config_dir = Path(config.training.output_dir)
        save_config(config, str(resolved_config_dir / "config.resolved.yaml"))

    # Load validation data into memory (typically <100k molecules, always small).
    # Training data is NOT loaded here — LineOffsetDataset reads it on demand.
    logger.info(f"Loading validation data from {config.data.val_data}")
    with open(config.data.val_data) as f:
        val_strings = [line.strip() for line in f if line.strip()]
    logger.info(f"Val samples: {len(val_strings)}")

    # Log configuration summary
    logger.info("=" * 60)
    logger.info("TRAINING CONFIGURATION")
    logger.info("=" * 60)
    logger.info(
        f"Model: {MODDED_GPT_NUM_LAYERS} fixed layers, {config.model.model_dim} dim, "
        f"{config.model.num_heads} heads"
    )
    logger.info(
        f"Data: batch_size={config.data.batch_size}, max_length={config.data.max_length}"
    )
    logger.info(
        f"Optimizer: Adam LR={config.optimizer.learning_rate}, "
        f"Muon LR={config.optimizer.muon_learning_rate}"
    )
    logger.info(
        f"Training: {config.training.num_epochs} epochs, "
        f"{config.scheduler.max_steps} max steps"
    )
    logger.info(f"Output: {config.training.output_dir}")
    logger.info("=" * 60)

    # Train model — pass the file path so LineOffsetDataset is used.
    logger.info("Starting training...")
    train_from_config(
        config=config,
        tokenizer=tokenizer,
        train_data_path=config.data.train_data,
        val_strings=val_strings,
        resolved_config_dir=resolved_config_dir,
    )

    if _is_global_zero_process():
        logger.info("=" * 60)
        logger.info("Training completed!")
        logger.info("=" * 60)

if __name__ == "__main__":
    main()
