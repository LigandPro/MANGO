import time
from collections.abc import Callable
from typing import Any

import pytorch_lightning as pl
import torch
import torch.nn.functional as F
from rdkit import Chem
from torch.utils.data import DataLoader, Dataset

from mango.mol_tokenizers.smiles_tokenizers import AtomWiseTokenizer
from mango.optimizers.ademamix import AdEMAMix
from mango.RL.curriculum.runtime import CurriculumRuntime
from mango.RL.temperature_scheduler import AdaptiveTemperatureScheduler

# Import our local modules
from mango.sample_cli import load_model



class DummyDataset(Dataset):
    """Dummy dataset to satisfy PyTorch Lightning's dataloader requirement."""

    def __init__(self, n_steps: int):
        self.n_steps = n_steps

    def __len__(self) -> int:
        return self.n_steps

    def __getitem__(self, idx: int) -> int:
        return idx


class MANGORL(pl.LightningModule):
    """
    REINVENT-style RL for GPT-based molecular generator.

    Uses the REINVENT objective:
        augmented_likelihood = prior_log_prob + sigma * score
        loss = (augmented_likelihood - agent_log_prob)^2

    With additional regularization to prevent mode collapse:
        - KL divergence from prior (keeps agent close to prior)
        - Entropy bonus (encourages exploration)

    Reference: https://github.com/MarcusOlivecrona/REINVENT

    Memory optimization: Prior can be placed on a separate device to reduce
    GPU memory usage on the main training device.
    """

    def __init__(
        self,
        prior_ckpt: str,
        agent_ckpt: str,
        tokenizer: AtomWiseTokenizer,
        reward_fn: Callable[[list[str]], list[float]],
        sigma: float = 60.0,
        batch_size: int = 64,
        max_length: int = 100,
        learning_rate: float = 5e-4,
        n_steps: int = 3000,
        kl_coef: float = 0.5,
        entropy_coef: float = 0.01,
        training_temperature: float = 1.0,
        prior_device: str | None = None,
        optimizer: str | None = "Adam",
        diversity_config: dict | None = None,
        adaptive_temperature_config: dict[str, bool | float | int | str] | None = None,
        curriculum_runtime: CurriculumRuntime | None = None,
    ) -> None:
        """
        Initialize REINVENT RL module.

        Args:
            prior_ckpt: Path to prior model checkpoint (frozen)
            agent_ckpt: Path to agent model checkpoint (trainable)
            tokenizer: Tokenizer for molecular encoding/decoding
            reward_fn: Function that takes list of SMILES and returns reward tensor
            sigma: Scaling factor for reward in augmented likelihood
            batch_size: Number of molecules to generate per step
            max_length: Maximum sequence length for generation
            learning_rate: Learning rate for agent optimizer
            n_steps: Number of training steps
            kl_coef: Coefficient for KL divergence penalty from prior (prevents drift)
            entropy_coef: Coefficient for entropy bonus (encourages exploration)
            training_temperature: Sampling temperature used during RL training generation
            prior_device: Device for prior model (e.g., "cuda:1", "cpu").
                          If None, uses same device as agent.
            diversity_config: Dictionary with diversity filter settings (optional)
            adaptive_temperature_config: Adaptive temperature scheduler settings
        """
        super().__init__()
        self.save_hyperparameters(
            ignore=[
                "tokenizer",
                "reward_fn",
                "prior_ckpt",
                "agent_ckpt",
                "diversity_config",
                "curriculum_runtime",
            ]
        )

        self._prior_ckpt = prior_ckpt
        self._prior_device = prior_device
        self.prior = None  # Lazy load to allow device placement

        # Load agent model (trainable)
        self.agent = load_model(agent_ckpt, tokenizer, "cpu")
        self.agent.train()

        # Validate tokenizer vs model vocab (common cause of CUDA device-side assert)
        model_vocab_size = self.agent.model.vocab_size
        tokenizer_vocab_size = tokenizer.vocab_size
        if tokenizer_vocab_size > model_vocab_size:
            raise ValueError(
                f"Tokenizer vocab_size ({tokenizer_vocab_size}) exceeds model vocab_size "
                f"({model_vocab_size}). This causes embedding index out-of-bounds and CUDA "
                "device-side assert. Use the same tokenizer as pretraining."
            )
        special_ids = [
            tokenizer.pad_token_id,
            tokenizer.bos_token_id,
            tokenizer.eos_token_id,
        ]
        if hasattr(tokenizer, "unk_token_id"):
            special_ids.append(tokenizer.unk_token_id)
        invalid = [tid for tid in special_ids if tid < 0 or tid >= model_vocab_size]
        if invalid:
            raise ValueError(
                f"Tokenizer special token IDs {invalid} are out of model vocab range "
                f"[0, {model_vocab_size - 1}]. Use the same tokenizer as pretraining."
            )

        self.tokenizer = tokenizer
        self.reward_fn = reward_fn
        self.sigma = sigma
        self._base_sigma = sigma
        self.batch_size = batch_size
        self.max_length = max_length
        self.learning_rate = learning_rate
        self.n_steps = n_steps
        self.kl_coef = kl_coef
        self.entropy_coef = entropy_coef
        self.optimizer = optimizer
        self.training_temperature = max(float(training_temperature), 1e-6)
        self._base_training_temperature = max(float(training_temperature), 1e-6)
        self._scheduler_step_counter = 0
        self.temperature_scheduler = AdaptiveTemperatureScheduler.from_config_dict(
            adaptive_temperature_config
        )
        self.curriculum_runtime = curriculum_runtime
        self.curriculum_enabled = (
            curriculum_runtime is not None and curriculum_runtime.enabled
        )
        self._last_curriculum_update = None

        # Initialize diversity filters if enabled
        self.experience_replay = None
        self.scaffold_memory = None
        self.smiles_repetition_memory = None
        self.replay_sample_every_n_steps = None

        if diversity_config is not None:
            from mango.RL.diversity import (
                ExperienceReplay,
                ScaffoldMemory,
                SmilesRepetitionMemory,
            )

            if diversity_config.get("use_experience_replay", False):
                self.experience_replay = ExperienceReplay(
                    capacity=diversity_config.get("replay_capacity", 1000),
                    score_threshold=diversity_config.get("replay_threshold", 0.8),
                    sampling_strategy=diversity_config.get(
                        "replay_sampling_strategy", "uniform"
                    ),
                )
                self.replay_sample_every_n_steps = diversity_config.get(
                    "replay_sample_every_n_steps", 10
                )
                self.replay_sample_size = diversity_config.get("replay_sample_size", 16)
                print(f"Experience replay enabled: {self.experience_replay}")

            if diversity_config.get("use_scaffold_memory", False):
                self.scaffold_memory = ScaffoldMemory(
                    capacity=diversity_config.get("scaffold_capacity", 500),
                    penalty_strength=diversity_config.get(
                        "scaffold_penalty_strength", 0.5
                    ),
                    penalty_threshold=diversity_config.get(
                        "scaffold_penalty_threshold", 5
                    ),
                )
                print(f"Scaffold memory enabled: {self.scaffold_memory}")

            if diversity_config.get("use_smiles_repetition_memory", False):
                self.smiles_repetition_memory = SmilesRepetitionMemory(
                    capacity=diversity_config.get("smiles_repetition_capacity", 10000),
                    weight=diversity_config.get("smiles_repetition_weight", 0.1),
                )
                print(
                    f"SMILES repetition memory enabled: {self.smiles_repetition_memory}"
                )

        if self.curriculum_enabled and self.curriculum_runtime is not None:
            self.curriculum_runtime.register_transition_hook(
                "purge_scaffold", self._purge_scaffold_memories
            )
            self.curriculum_runtime.register_transition_hook(
                "purge_all", self._purge_all_memories
            )

    def _ensure_prior_loaded(self) -> None:
        """Lazy load prior model on first use."""
        if self.prior is not None:
            return

        # Determine prior device
        if self._prior_device is not None:
            prior_device = torch.device(self._prior_device)
        else:
            prior_device = self.device

        # Load prior model (frozen)
        self.prior = load_model(self._prior_ckpt, self.tokenizer, prior_device)
        for param in self.prior.parameters():
            param.requires_grad = False
        self.prior.eval()

        print(f"Prior model loaded on device: {prior_device}")

    @torch.no_grad()
    def _sample_sequences_batched(
        self, batch_size: int, max_length: int
    ) -> list[list[int]]:
        """
        Sample sequences from agent WITHOUT building gradient graph.

        This is much faster and memory-efficient than sampling with gradients.
        Gradients are computed separately in a single batched forward pass.

        Args:
            batch_size: Number of sequences to generate
            max_length: Maximum sequence length

        Returns:
            List of token id sequences
        """
        # Initialize all sequences with BOS token
        sequences = [[self.tokenizer.bos_token_id] for _ in range(batch_size)]
        finished = [False] * batch_size

        for _ in range(max_length - 1):
            # Check if all sequences are finished
            if all(finished):
                break

            # Get indices of unfinished sequences
            active_indices = [i for i, f in enumerate(finished) if not f]
            if not active_indices:
                break

            # Prepare batch of active sequences (pad to same length for batching)
            active_seqs = [sequences[i] for i in active_indices]
            max_len = max(len(s) for s in active_seqs)

            # Pad sequences for batched forward pass
            padded_batch = []
            for seq in active_seqs:
                padded = seq + [self.tokenizer.pad_token_id] * (max_len - len(seq))
                padded_batch.append(padded)

            input_ids = torch.tensor(padded_batch, device=self.device)

            # Batched forward pass (no gradients)
            logits = self.agent(input_ids)  # [active_batch, seq_len, vocab]

            # Get logits for last real token of each sequence
            last_logits = []
            for i, seq in enumerate(active_seqs):
                last_logits.append(logits[i, len(seq) - 1])
            last_logits = torch.stack(last_logits)  # [active_batch, vocab]

            # Sample next tokens
            temperature = max(float(self.training_temperature), 1e-6)
            temperature_scaled_logits = last_logits.float() / temperature
            probs = F.softmax(temperature_scaled_logits, dim=-1)
            next_tokens = torch.multinomial(probs, num_samples=1).squeeze(-1)

            # Update sequences
            model_vocab_size = self.agent.model.vocab_size
            for idx, active_idx in enumerate(active_indices):
                next_token = next_tokens[idx].item()
                if next_token < 0 or next_token >= model_vocab_size:
                    raise ValueError(
                        f"Sampled invalid token id {next_token} (expected [0, {model_vocab_size - 1}]). "
                        "Possible causes: NaN/Inf in logits, or vocab mismatch. "
                        "Run with CUDA_LAUNCH_BLOCKING=1 for precise error location."
                    )
                sequences[active_idx].append(next_token)
                if next_token == self.tokenizer.eos_token_id:
                    finished[active_idx] = True

        return sequences

    def _pad_sequences(
        self, sequences: list[list[int]], device: torch.device | None = None
    ) -> torch.Tensor:
        """
        Pad sequences to same length for batched processing.

        Args:
            sequences: List of token id sequences
            device: Target device (defaults to self.device)

        Returns:
            Padded tensor of shape [batch_size, max_seq_len]
        """
        if device is None:
            device = self.device
        max_len = max(len(seq) for seq in sequences)
        padded = []
        for seq in sequences:
            pad_len = max_len - len(seq)
            padded_seq = seq + [self.tokenizer.pad_token_id] * pad_len
            padded.append(padded_seq)
        return torch.tensor(padded, device=device)

    def _encode_replay_sequence(self, representation: str) -> list[int] | None:
        """Encode replay input without exceeding the agent context window.

        A sequence generated at the context limit can lack EOS. Re-encoding its
        decoded representation with both BOS and EOS would add one token beyond
        that limit. Preserve the complete molecular payload in that case and
        omit EOS, matching the original on-policy sequence.
        """
        payload = self.tokenizer.encode(representation, add_special_tokens=False)
        model_max_length = int(
            getattr(self.agent.model, "max_seq_len", self.max_length)
        )
        context_limit = min(int(self.max_length), model_max_length)
        if len(payload) + 1 > context_limit:
            return None

        sequence = [self.tokenizer.bos_token_id, *payload]
        if len(sequence) < context_limit:
            sequence.append(self.tokenizer.eos_token_id)
        return sequence

    def _compute_sequence_log_probs(
        self,
        model: torch.nn.Module,
        batch_ids: torch.Tensor,
        return_entropy: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """
        Compute log probabilities for sequences in a single batched forward pass.

        Args:
            model: Model to use (agent or prior)
            batch_ids: Padded sequence tensor [batch_size, seq_len]
            return_entropy: If True, also return per-sequence entropy

        Returns:
            Sequence log likelihoods [batch_size]
            If return_entropy: tuple of (log_likelihoods, entropy)
        """
        logits = model(batch_ids)  # [batch_size, seq_len, vocab_size]
        logits = logits.float()

        shift_logits = logits[:, :-1, :]  # [batch_size, seq_len-1, vocab_size]
        shift_labels = batch_ids[:, 1:]  # [batch_size, seq_len-1]

        log_probs = F.log_softmax(shift_logits, dim=-1)
        probs = F.softmax(shift_logits, dim=-1)

        token_lls = log_probs.gather(2, shift_labels.unsqueeze(-1)).squeeze(-1)

        # Mask out padding tokens
        mask = (shift_labels != self.tokenizer.pad_token_id).float()
        token_lls = token_lls * mask

        seq_log_likelihoods = token_lls.sum(dim=1)

        if return_entropy:
            # Compute entropy: -sum(p * log(p))
            token_entropy = -(probs * log_probs).sum(dim=-1)  # [batch, seq_len-1]
            token_entropy = token_entropy * mask
            seq_entropy = token_entropy.sum(dim=1) / (
                mask.sum(dim=1) + 1e-8
            )  # Normalize by length
            return seq_log_likelihoods, seq_entropy

        return seq_log_likelihoods

    def _sequences_to_smiles(self, sequences: list[list[int]]) -> list[str | None]:
        """
        Convert token sequences to SMILES strings.

        This method decodes sequences from the model's native representation
        and converts to SMILES format for reward computation and metrics.

        Args:
            sequences: List of token id sequences

        Returns:
            List of SMILES strings (None for invalid)
        """
        smiles_list = []
        for sequence in sequences:
            try:
                # Decode to string in model's native representation
                tokens = [
                    t
                    for t in sequence[1:]  # Remove BOS
                    if t
                    not in [self.tokenizer.eos_token_id, self.tokenizer.pad_token_id]
                ]
                decoded_string = self.tokenizer.decode(tokens)

                # Convert to SMILES if needed
                if self.tokenizer.representation.name == "smiles":
                    smiles = decoded_string
                else:
                    # Convert from other representation to SMILES
                    smiles = self.tokenizer.representation.convert_to_smiles(
                        decoded_string
                    )

                # Validate SMILES
                mol = Chem.MolFromSmiles(smiles, sanitize=True)
                if mol is not None:
                    smiles_list.append(smiles)
                else:
                    smiles_list.append(None)
            except Exception:
                smiles_list.append(None)
        return smiles_list

    def training_step(self, batch: Any, batch_idx: int) -> torch.Tensor:
        """
        Perform one REINVENT training step.

        Optimized version:
        1. Sample sequences WITHOUT gradients (fast)
        2. Compute agent log_probs in ONE batched forward pass (with gradients)
        3. Compute prior log_probs in ONE batched forward pass (no gradients)

        Loss components:
        - REINVENT loss: (augmented_likelihood - agent_log_prob)^2
        - KL penalty: keeps agent close to prior (prevents drift)
        - Entropy bonus: encourages exploration (prevents mode collapse)

        Args:
            batch: Unused (we generate our own data)
            batch_idx: Batch index for logging

        Returns:
            Training loss
        """
        _t0 = time.perf_counter()

        # Ensure prior is loaded
        self._ensure_prior_loaded()

        # Apply stage-level temperature override before sampling.
        active_stage = self._get_active_curriculum_stage()
        if active_stage is not None and active_stage.training_temperature is not None:
            self.training_temperature = max(
                float(active_stage.training_temperature), 1e-6
            )

        # Step 1: Sample sequences WITHOUT gradients (fast, memory efficient)
        sequences = self._sample_sequences_batched(self.batch_size, self.max_length)

        # Convert to SMILES for reward calculation
        # This keeps downstream reward/diversity components representation-agnostic.
        smiles_list = self._sequences_to_smiles(sequences)

        # Pad sequences for batched processing
        padded_seqs = self._pad_sequences(sequences)

        _t_sample = time.perf_counter()

        # Step 2: Compute agent log_probs WITH gradients (single forward pass)
        # Also get entropy for regularization
        agent_log_probs, agent_entropy = self._compute_sequence_log_probs(
            self.agent, padded_seqs, return_entropy=True
        )

        _t_agent = time.perf_counter()

        # Step 3: Compute prior log_probs WITHOUT gradients
        # Move sequences to prior device if needed
        prior_device = next(self.prior.parameters()).device
        if prior_device != self.device:
            padded_seqs_prior = self._pad_sequences(sequences, device=prior_device)
        else:
            padded_seqs_prior = padded_seqs

        with torch.no_grad():
            prior_log_probs = self._compute_sequence_log_probs(
                self.prior, padded_seqs_prior, return_entropy=False
            )
            # Move back to agent device if needed
            prior_log_probs = prior_log_probs.to(self.device)

        _t_prior = time.perf_counter()

        # Calculate scores (rewards) with detailed metrics
        score, metric_details = self._compute_rewards(
            smiles_list, return_detailed=True, for_replay=False
        )
        if not isinstance(score, torch.Tensor):
            score = torch.tensor(score, device=self.device, dtype=torch.float32)
        score = score.to(self.device)
        if not torch.isfinite(score).all():
            raise ValueError("Reward function returned a non-finite score")

        # Apply scaffold memory penalties if enabled
        if self.scaffold_memory is not None:
            scaffold_penalties = self.scaffold_memory.get_penalty(smiles_list)
            scaffold_penalties = torch.tensor(
                scaffold_penalties, device=self.device, dtype=torch.float32
            )
            score = score * scaffold_penalties

        # Apply molecule repetition penalties if enabled.
        # Penalties are computed from past counts only (pre-update state).
        smiles_repetition_penalties = None
        if self.smiles_repetition_memory is not None:
            smiles_repetition_penalties = self.smiles_repetition_memory.get_penalty(
                smiles_list
            )
            repetition_penalty_tensor = torch.tensor(
                smiles_repetition_penalties,
                device=self.device,
                dtype=torch.float32,
            )
            score = score * repetition_penalty_tensor

        # Update memories after scoring so current batch does not self-penalize.
        if self.scaffold_memory is not None:
            self.scaffold_memory.update(smiles_list)
        if self.smiles_repetition_memory is not None:
            self.smiles_repetition_memory.update(smiles_list)

        _t_reward = time.perf_counter()

        # Update experience replay if enabled
        if self.experience_replay is not None:
            self.experience_replay.update(smiles_list, score.cpu().numpy())

        # Compute diversity bonus: extra reward for unique molecules in batch
        valid_smiles = [s for s in smiles_list if s is not None]
        unique_smiles = set(valid_smiles)
        diversity = len(unique_smiles) / max(len(valid_smiles), 1)

        # Adaptive training temperature scheduler based on train/mean_score.
        self._scheduler_step_counter += 1
        scheduler_update = self.temperature_scheduler.update(
            current_temperature=self.training_temperature,
            score_value=float(score.mean().detach().item()),
            step=self._scheduler_step_counter,
        )
        self.training_temperature = scheduler_update.temperature

        # Experience replay: periodically resample from buffer
        # This happens AFTER the main batch has been processed
        replay_loss: torch.Tensor | None = None
        if (
            self.experience_replay is not None
            and len(self.experience_replay) > 0
            and batch_idx % self.replay_sample_every_n_steps == 0
        ):
            # Sample from replay buffer
            replay_samples = self.experience_replay.sample(n=self.replay_sample_size)

            if replay_samples:
                # Convert replay SMILES to sequences (SMILES -> native repr -> tokens)
                replay_sequences = []
                replay_smiles = []
                replay_score_values = []
                for smiles, stored_score in replay_samples:
                    try:
                        if self.tokenizer.representation.name == "smiles":
                            repr_str = smiles
                        else:
                            repr_str = (
                                self.tokenizer.representation.convert_from_smiles(
                                    smiles
                                )
                            )
                        sequence = self._encode_replay_sequence(repr_str)
                        if sequence is None:
                            continue
                        replay_sequences.append(sequence)
                        replay_smiles.append(smiles)
                        replay_score_values.append(stored_score)
                    except Exception:
                        # Skip the SMILES and its score together when conversion fails.
                        continue

                if replay_sequences:
                    # Pad replay sequences
                    replay_padded = self._pad_sequences(replay_sequences)

                    # Compute agent log probs for replay (with gradients)
                    replay_agent_lps, _ = self._compute_sequence_log_probs(
                        self.agent, replay_padded, return_entropy=True
                    )

                    # Compute prior log probs for replay (no gradients)
                    prior_device = next(self.prior.parameters()).device
                    if prior_device != self.device:
                        replay_padded_prior = self._pad_sequences(
                            replay_sequences, device=prior_device
                        )
                    else:
                        replay_padded_prior = replay_padded

                    with torch.no_grad():
                        replay_prior_lps = self._compute_sequence_log_probs(
                            self.prior, replay_padded_prior, return_entropy=False
                        )
                        replay_prior_lps = replay_prior_lps.to(self.device)

                    # Reuse the score assigned when the experience was observed.
                    # This preserves any diversity penalties applied at insertion.
                    replay_scores = torch.tensor(
                        replay_score_values, device=self.device, dtype=torch.float32
                    )

                    # Apply REINVENT loss to replay samples
                    effective_sigma = self._get_effective_sigma()
                    replay_aug_ll = replay_prior_lps + effective_sigma * replay_scores
                    replay_loss = torch.pow(replay_aug_ll - replay_agent_lps, 2).mean()

                    # Log replay statistics
                    self.log("replay/size", float(len(replay_smiles)))
                    self.log("replay/mean_score", replay_scores.mean())
                    self.log("replay/loss", replay_loss)

        # REINVENT objective:
        # augmented_likelihood = prior_log_prob + sigma * score
        # loss = (augmented_likelihood - agent_log_prob)^2
        effective_sigma = self._get_effective_sigma()
        augmented_likelihood = prior_log_probs + effective_sigma * score
        reinvent_loss = torch.pow(augmented_likelihood - agent_log_probs, 2).mean()

        # KL divergence penalty: KL(agent || prior) = agent_log_prob - prior_log_prob
        # Penalizes agent for deviating from prior
        kl_divergence = (agent_log_probs - prior_log_probs).mean()
        kl_loss = self.kl_coef * kl_divergence

        # Entropy bonus: encourage exploration by rewarding high entropy
        # Negative because we want to MAXIMIZE entropy (add to loss with negative sign)
        entropy_loss = -self.entropy_coef * agent_entropy.mean()

        # Total loss
        loss = reinvent_loss + kl_loss + entropy_loss

        # Add replay loss if it was computed (scaled down by 0.5 to avoid overwhelming)
        if replay_loss is not None:
            loss = loss + 0.5 * replay_loss

        # Ensure loss is float32 and finite (avoids AMP/gradient scaling issues)
        loss = loss.float()
        if not torch.isfinite(loss).item():
            raise ValueError(
                f"Loss is NaN or Inf (loss={loss.item()}). "
                "Check reward function outputs and model stability."
            )

        # Logging
        validity = len(valid_smiles) / len(smiles_list) if smiles_list else 0.0

        self.log("train/loss", loss, prog_bar=True)
        self.log("train/reinvent_loss", reinvent_loss)
        self.log("train/kl_divergence", kl_divergence)
        self.log("train/entropy", agent_entropy.mean())
        self.log("train/validity", validity, prog_bar=True)
        self.log("train/diversity", diversity, prog_bar=True)
        self.log("train/mean_score", score.mean(), prog_bar=True)
        self.log("train/max_score", score.max())
        self.log("train/mean_agent_ll", agent_log_probs.mean())
        self.log("train/mean_prior_ll", prior_log_probs.mean())
        self.log("scheduler/training_temperature", float(self.training_temperature))
        self.log(
            "scheduler/plateau_detected",
            float(scheduler_update.plateau_detected),
        )
        self.log(
            "scheduler/temperature_increase_event",
            float(scheduler_update.increase_event),
        )
        self.log("scheduler/num_increases", float(scheduler_update.num_increases))
        if self.curriculum_enabled:
            self.log("curriculum/effective_sigma", float(effective_sigma))

        if self.curriculum_enabled and self.curriculum_runtime is not None:
            curriculum_update = self.curriculum_runtime.update(
                mean_score=float(score.mean().detach().item()),
                global_step=self._scheduler_step_counter,
            )
            self._last_curriculum_update = curriculum_update
            self._handle_curriculum_transition(curriculum_update)
            active_stage_after = self._get_active_curriculum_stage()
            stage_name = (
                active_stage_after.name
                if active_stage_after is not None
                else "disabled"
            )
            self.log("curriculum/stage_index", float(curriculum_update.stage_index))
            self.log("curriculum/stage_step", float(curriculum_update.stage_step))
            self.log(
                "curriculum/transition_event", float(curriculum_update.transitioned)
            )
            self.log(
                "curriculum/num_transitions",
                float(self.curriculum_runtime.engine.num_transitions),
            )
            # Text values are also logged via print for terminal visibility.
            if curriculum_update.transitioned:
                print(
                    f"[curriculum] transition: {curriculum_update.previous_stage_index} -> "
                    f"{curriculum_update.stage_index} reason={curriculum_update.reason} "
                    f"stage={stage_name}"
                )
            self.log(
                "curriculum/termination_reason_code",
                float(len(curriculum_update.reason)),
            )

        # Log individual metric components
        for metric_name, metric_scores in metric_details.items():
            # Log mean value for each metric (raw, modified, weighted)
            mean_value = metric_scores.mean()
            self.log(f"metrics/{metric_name}", mean_value)

        # Log diversity filter statistics
        if self.scaffold_memory is not None:
            stats = self.scaffold_memory.get_statistics()
            self.log("diversity/num_unique_scaffolds", stats["num_unique_scaffolds"])
            self.log("diversity/scaffold_mean_count", stats["mean_count"])

        if self.smiles_repetition_memory is not None:
            repetition_stats = self.smiles_repetition_memory.get_statistics()
            self.log(
                "diversity/smiles_repetition_cache_size",
                repetition_stats["cache_size"],
            )
            self.log(
                "diversity/smiles_repetition_mean_count",
                repetition_stats["mean_count"],
            )
            self.log(
                "diversity/smiles_repetition_total_evictions",
                repetition_stats["total_evictions"],
            )
            if smiles_repetition_penalties is not None:
                self.log(
                    "diversity/smiles_repetition_mean_penalty",
                    float(smiles_repetition_penalties.mean()),
                )

        if self.experience_replay is not None:
            stats = self.experience_replay.get_statistics()
            self.log("diversity/replay_buffer_size", stats["size"])
            if stats["size"] > 0:
                self.log("diversity/replay_mean_score", stats["mean_score"])

        _t_end = time.perf_counter()
        self.log("profiling/sampling_sec", _t_sample - _t0)
        self.log("profiling/agent_forward_sec", _t_agent - _t_sample)
        self.log("profiling/prior_forward_sec", _t_prior - _t_agent)
        self.log("profiling/reward_sec", _t_reward - _t_prior)
        self.log("profiling/loss_and_logging_sec", _t_end - _t_reward)
        self.log("profiling/total_step_sec", _t_end - _t0)

        return loss

    def _compute_rewards(
        self,
        smiles_list: list[str | None],
        return_detailed: bool,
        for_replay: bool,
    ) -> Any:
        """Compute rewards via curriculum runtime when enabled."""
        if self.curriculum_enabled and self.curriculum_runtime is not None:
            return self.curriculum_runtime.compute_rewards(
                smiles_list=smiles_list,
                return_detailed=return_detailed,
                for_replay=for_replay,
            )
        return self.reward_fn(smiles_list, return_detailed=return_detailed)

    def _get_active_curriculum_stage(self):
        """Return active stage config if curriculum is enabled."""
        if not self.curriculum_enabled or self.curriculum_runtime is None:
            return None
        return self.curriculum_runtime.active_stage()

    def _get_effective_sigma(self) -> float:
        """Return sigma from active stage override or baseline."""
        active_stage = self._get_active_curriculum_stage()
        if active_stage is not None and active_stage.sigma is not None:
            return float(active_stage.sigma)
        return float(self._base_sigma)

    def _purge_scaffold_memories(self) -> None:
        """Clear scaffold-related memories on transition."""
        if self.scaffold_memory is not None:
            self.scaffold_memory.clear()
        if self.smiles_repetition_memory is not None:
            self.smiles_repetition_memory.clear()

    def _purge_all_memories(self) -> None:
        """Clear all replay/scaffold memories on transition."""
        self._purge_scaffold_memories()
        if self.experience_replay is not None:
            self.experience_replay.clear()

    def _handle_curriculum_transition(self, curriculum_update) -> None:
        """Apply transition side effects after stage update."""
        if (
            not curriculum_update.transitioned
            or not self.curriculum_enabled
            or self.curriculum_runtime is None
        ):
            return
        if self.curriculum_runtime.should_reset_adaptive_temperature_on_transition():
            self.training_temperature = self._base_training_temperature
        if self.curriculum_runtime.should_reset_replay_on_transition():
            if self.experience_replay is not None:
                self.experience_replay.clear()

    def on_save_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        """Persist curriculum runtime state in checkpoints."""
        if self.curriculum_enabled and self.curriculum_runtime is not None:
            checkpoint["curriculum_runtime_state"] = (
                self.curriculum_runtime.state_dict()
            )

    def on_load_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        """Restore curriculum runtime state from checkpoints."""
        if self.curriculum_enabled and self.curriculum_runtime is not None:
            state = checkpoint.get("curriculum_runtime_state")
            if isinstance(state, dict):
                self.curriculum_runtime.load_state_dict(state)

    def configure_optimizers(self) -> torch.optim.Optimizer:
        """Configure optimizer for the agent model."""
        if self.optimizer == "Adam":
            return torch.optim.Adam(self.agent.parameters(), lr=self.learning_rate)
        if self.optimizer == "AdEMAMix":
            return AdEMAMix(self.agent.parameters(), lr=self.learning_rate)
        raise ValueError(f"Unsupported RL optimizer: {self.optimizer}")

    def train_dataloader(self) -> DataLoader:
        """Return dummy dataloader (we generate our own data)."""
        dataset = DummyDataset(self.n_steps)
        return DataLoader(dataset, batch_size=1, shuffle=False)

    def generate(
        self,
        tokenizer: AtomWiseTokenizer,
        prompt: str = "",
        max_new_tokens: int = 100,
        temperature: float = 1.0,
        top_k: int | None = None,
    ) -> str:
        """
        Generate SMILES string from the agent model.

        This method is required by MolecularSamplingCallback.

        Args:
            tokenizer: Tokenizer instance
            prompt: Starting string in model's representation (can be empty)
            max_new_tokens: Maximum number of tokens to generate
            temperature: Sampling temperature
            top_k: If set, only sample from top k tokens

        Returns:
            Generated string in model's representation
        """
        return self.agent.generate(
            tokenizer=tokenizer,
            prompt=prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            return_smiles=False,  # Callback converts to SMILES for metrics
        )
