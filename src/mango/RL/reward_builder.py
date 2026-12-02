"""
Reward function builder for REINVENT RL.

Converts declarative RewardConfig into an executable reward function
that computes weighted, modified metric scores for molecular generation.
"""

from collections.abc import Callable
from typing import Any

import numpy as np
import torch

from mango.RL.config import RewardConfig
from mango.RL.metrics import MetricRegistry
from mango.RL.modifiers import (
    gaussian_threshold,
    linear_sigmoid_threshold,
    linear_threshold,
    min_max_scale,
    sigmoid_threshold,
    step_threshold,
)


class RewardBuilder:
    """
    Builds reward functions from declarative configuration.

    Takes a RewardConfig (list of metrics with weights, modes, modifiers)
    and creates a callable reward function that:
    1. Computes raw metric values
    2. Applies modifiers (thresholds, scaling)
    3. Weights and aggregates scores
    4. Handles invalid molecules

    Example:
        config = RewardConfig(
            metrics=[
                MetricConfig(name="qed", weight=1.0, mode="max",
                             modifier="linear_threshold", kwargs={"upper": 0.5, "buffer": 0.2}),
                MetricConfig(name="mol_logp", weight=0.5, mode="between",
                             modifier="gaussian_threshold", kwargs={"mu": 2.5, "sigma": 1.0})
            ],
            invalid_penalty=-1.0
        )
        builder = RewardBuilder(config)
        reward_fn = builder.build()

        # Use reward function
        scores = reward_fn(["CCO", "c1ccccc1", None])  # [0.8, 0.6, -1.0]
    """

    # Map modifier names to functions
    MODIFIER_REGISTRY: dict[str, Callable] = {
        "min_max_scale": min_max_scale,
        "step_threshold": step_threshold,
        "linear_threshold": linear_threshold,
        "gaussian_threshold": gaussian_threshold,
        "sigmoid_threshold": sigmoid_threshold,
        "linear_sigmoid_threshold": linear_sigmoid_threshold,
    }

    # Modifier param names by (modifier, mode) -> ordered list for threshold tuple
    _MODIFIER_PARAMS: dict[tuple[str, str], list[str]] = {
        ("step_threshold", "max"): ["threshold"],
        ("step_threshold", "min"): ["threshold"],
        ("step_threshold", "between"): ["lower", "upper"],
        ("linear_threshold", "max"): ["upper", "buffer"],
        ("linear_threshold", "min"): ["lower", "buffer"],
        ("linear_threshold", "between"): ["lower", "upper", "buffer"],
        ("gaussian_threshold", "max"): ["mu", "sigma"],
        ("gaussian_threshold", "min"): ["mu", "sigma"],
        ("gaussian_threshold", "between"): ["mu", "sigma"],
        ("sigmoid_threshold", "max"): ["loc", "scale"],
        ("sigmoid_threshold", "min"): ["loc", "scale"],
        ("linear_sigmoid_threshold", "max"): ["loc", "scale"],
        ("linear_sigmoid_threshold", "min"): ["loc", "scale"],
    }

    def __init__(self, config: RewardConfig):
        """
        Initialize reward builder with configuration.

        Args:
            config: RewardConfig with metrics, weights, modifiers
        """
        self.config = config
        self._validate_config()

    def _validate_config(self) -> None:
        """
        Validate configuration for common errors.

        Raises:
            ValueError: If configuration is invalid
        """
        if not self.config.metrics:
            raise ValueError("RewardConfig must have at least one metric")

        for metric_config in self.config.metrics:
            # Check metric exists in registry
            if not MetricRegistry.is_registered(metric_config.name):
                available = MetricRegistry.list_metrics()
                raise ValueError(
                    f"Unknown metric: '{metric_config.name}'. Available: {available}"
                )

            # Check modifier exists (if specified)
            if metric_config.modifier is not None:
                if metric_config.modifier not in self.MODIFIER_REGISTRY:
                    available = list(self.MODIFIER_REGISTRY.keys())
                    raise ValueError(
                        f"Unknown modifier: '{metric_config.modifier}'. "
                        f"Available: {available}"
                    )

            # Check mode is valid
            if metric_config.mode not in ["min", "max", "between"]:
                raise ValueError(
                    f"Invalid mode: '{metric_config.mode}'. "
                    f"Must be 'min', 'max', or 'between'"
                )

    @classmethod
    def _get_modifier_param_names(cls, modifier: str, mode: str) -> list[str]:
        """Return ordered param names for modifier+mode. Sigmoid modifiers use min/max only."""
        key = (modifier, mode)
        if key in cls._MODIFIER_PARAMS:
            return cls._MODIFIER_PARAMS[key]
        if (
            modifier in ("sigmoid_threshold", "linear_sigmoid_threshold")
            and mode == "between"
        ):
            raise ValueError(
                f"Modifier '{modifier}' does not support mode 'between'. Use 'min' or 'max'."
            )
        return []

    @classmethod
    def _build_modifier_threshold(
        cls, modifier: str, mode: str, kwargs: dict[str, Any]
    ) -> float | tuple[float, ...]:
        """
        Build threshold (scalar or tuple) from named modifier params in kwargs.

        Raises:
            ValueError: If required params are missing
        """
        param_names = cls._get_modifier_param_names(modifier, mode)
        if not param_names:
            return ()  # min_max_scale has no params

        missing = [p for p in param_names if p not in kwargs]
        if missing:
            raise ValueError(
                f"Modifier '{modifier}' (mode={mode}) requires {param_names} in kwargs "
                f"for this metric. Missing: {missing}"
            )

        values = [kwargs[p] for p in param_names]
        if len(values) == 1:
            return float(values[0])
        return tuple(float(v) for v in values)

    @classmethod
    def _modifier_param_names(cls, modifier: str, mode: str) -> set[str]:
        """Return set of param names to exclude from metric kwargs."""
        return set(cls._get_modifier_param_names(modifier, mode))

    def build(self) -> Callable[[list[str | None]], list[float]]:
        """
        Build the reward function from configuration.

        Returns:
            Callable that takes list of SMILES and returns list of rewards
        """
        # Create metric instances
        metric_instances = []
        for metric_config in self.config.metrics:
            try:
                # Separate metric kwargs from modifier kwargs
                exclude = (
                    self._modifier_param_names(
                        metric_config.modifier, metric_config.mode
                    )
                    if metric_config.modifier is not None
                    else set()
                )
                metric_kwargs = {
                    k: v for k, v in metric_config.kwargs.items() if k not in exclude
                }

                metric = MetricRegistry.create(metric_config.name, **metric_kwargs)
                metric_instances.append((metric, metric_config))
            except Exception as e:
                raise RuntimeError(
                    f"Failed to create metric '{metric_config.name}': {e}"
                ) from e

        invalid_penalty = self.config.invalid_penalty
        aggregation = self.config.aggregation

        # Validate aggregation method
        if aggregation not in ["arithmetic", "geometric"]:
            raise ValueError(
                f"Invalid aggregation method: '{aggregation}'. "
                f"Must be 'arithmetic' or 'geometric'."
            )

        # Normalize weights to sum to 1.0 for weighted averaging
        total_weight = sum(mc.weight for mc in self.config.metrics)
        if total_weight == 0:
            raise ValueError("Total weight of metrics must be greater than 0")

        normalized_weights = {
            id(mc): mc.weight / total_weight for mc in self.config.metrics
        }

        def reward_fn(
            smiles_list: list[str | None], return_detailed: bool = False
        ) -> list[float] | tuple[list[float], dict[str, np.ndarray]]:
            """
            Compute rewards for a batch of molecules.

            Process:
            1. Compute raw metric scores
            2. Apply modifiers to map to [0,1] (if specified)
            3. Clip to [0,1] and warn if unmodified metrics exceed bounds
            4. Aggregate using weighted arithmetic or geometric mean

            Args:
                smiles_list: List of SMILES strings (may contain None)
                return_detailed: If True, also return individual metric scores

            Returns:
                If return_detailed=False: List of reward values in [0, 1] range
                If return_detailed=True: Tuple of (rewards, metric_details) where
                    metric_details is a dict mapping metric names to their score arrays
            """
            if not smiles_list:
                return ([], {}) if return_detailed else []

            batch_size = len(smiles_list)
            metric_details = {} if return_detailed else None

            # Store processed scores for each metric
            all_metric_scores = []

            # Compute each metric
            for metric, metric_config in metric_instances:
                # Compute raw scores
                raw_scores = metric.compute(smiles_list)  # numpy array

                # Store raw scores if detailed tracking enabled
                if return_detailed:
                    metric_details[f"{metric_config.name}_raw"] = raw_scores.copy()

                # Apply modifier if specified
                if metric_config.modifier is not None:
                    modifier_fn = self.MODIFIER_REGISTRY[metric_config.modifier]

                    # min_max_scale doesn't need threshold, others do
                    if metric_config.modifier == "min_max_scale":
                        processed_scores = modifier_fn(
                            raw_scores, mode=metric_config.mode
                        )
                    else:
                        threshold = self._build_modifier_threshold(
                            metric_config.modifier,
                            metric_config.mode,
                            metric_config.kwargs,
                        )
                        processed_scores = modifier_fn(
                            raw_scores, mode=metric_config.mode, threshold=threshold
                        )

                    # Store modified scores if detailed tracking enabled
                    if return_detailed:
                        metric_details[f"{metric_config.name}_modified"] = (
                            processed_scores.copy()
                        )
                else:
                    # No modifier: keep raw scores as-is
                    processed_scores = raw_scores

                # Clip to [0, 1] range and warn if needed
                if not metric_config.modifier:
                    # Check if unmodified scores are outside [0,1]
                    if (processed_scores < 0).any() or (processed_scores > 1).any():
                        import warnings

                        warnings.warn(
                            f"Metric '{metric_config.name}' has scores outside [0,1] range "
                            f"(min={processed_scores.min():.3f}, max={processed_scores.max():.3f}). "
                            f"Consider adding a modifier to properly map to [0,1]. "
                            f"Scores will be clipped.",
                            stacklevel=2,
                        )

                final_scores = np.clip(processed_scores, 0.0, 1.0)

                # Store final scores if detailed tracking enabled
                if return_detailed:
                    metric_details[f"{metric_config.name}_final"] = final_scores.copy()

                # Store metric scores and weights for aggregation
                normalized_weight = normalized_weights[id(metric_config)]
                all_metric_scores.append(
                    (final_scores, normalized_weight, metric_config)
                )

                # Store weighted contribution if detailed tracking enabled
                if return_detailed:
                    metric_details[f"{metric_config.name}_weighted"] = (
                        final_scores * normalized_weight
                    )

            # Aggregate scores using specified method
            total_scores = np.zeros(batch_size, dtype=np.float32)

            if aggregation == "arithmetic":
                # Weighted arithmetic mean: Σ(weight_i × score_i)
                for scores, weight, _ in all_metric_scores:
                    total_scores += weight * scores

            elif aggregation == "geometric":
                # Weighted geometric mean: Π(score_i ^ weight_i)
                # Initialize to 1 for product
                total_scores = np.ones(batch_size, dtype=np.float32)

                for scores, weight, _ in all_metric_scores:
                    # Add small epsilon to avoid log(0) issues
                    safe_scores = np.maximum(scores, 1e-8)
                    # Multiply by score^weight
                    total_scores *= np.power(safe_scores, weight)

            # Handle invalid molecules
            # Clip invalid_penalty to [0, 1] range
            clipped_invalid_penalty = np.clip(invalid_penalty, 0.0, 1.0)
            for i, smiles in enumerate(smiles_list):
                if smiles is None:
                    total_scores[i] = clipped_invalid_penalty

            # Ensure final scores are in [0, 1] range
            total_scores = np.clip(total_scores, 0.0, 1.0)

            if return_detailed:
                return total_scores.tolist(), metric_details
            return total_scores.tolist()

        return reward_fn

    @classmethod
    def register_modifier(
        cls,
        name: str,
        modifier_fn: Callable[
            [np.ndarray | torch.Tensor, str, Any], np.ndarray | torch.Tensor
        ],
    ) -> None:
        """
        Register a custom modifier function.

        Args:
            name: Modifier name for config
            modifier_fn: Function that transforms scores
                         Signature: (scores, mode, threshold) -> transformed_scores
        """
        cls.MODIFIER_REGISTRY[name] = modifier_fn

    @classmethod
    def list_modifiers(cls) -> list[str]:
        """
        Get list of available modifiers.

        Returns:
            List of registered modifier names
        """
        return list(cls.MODIFIER_REGISTRY.keys())
