"""
Registry for molecular metrics.

The MetricRegistry provides a central location to register and create
metric instances from configuration. Similar to TokenizerFactory pattern.
"""

from typing import Any

from .base import Metric


class MetricRegistry:
    """
    Central registry for molecular metrics.

    Metrics are registered by name and can be instantiated from config
    using the create() method. This enables config-driven reward functions.

    Example:
        # Register a metric
        MetricRegistry.register("qed", QEDMetric)

        # Create instance from config
        metric = MetricRegistry.create("qed", **kwargs)
    """

    _metrics: dict[str, type[Metric]] = {}

    @classmethod
    def register(cls, name: str, metric_class: type[Metric]) -> None:
        """
        Register a metric class with a unique name.

        Args:
            name: Unique identifier for the metric (e.g., "qed", "mol_wt")
            metric_class: Metric class to register (must inherit from Metric)

        Raises:
            ValueError: If name is already registered or metric_class is invalid
        """
        if not issubclass(metric_class, Metric):
            raise ValueError(
                f"Metric class must inherit from Metric, got {metric_class}"
            )

        if name in cls._metrics:
            # Allow re-registration (useful for testing/development)
            # but warn about it
            import warnings

            warnings.warn(
                f"Metric '{name}' is already registered. Overwriting with {metric_class}.",
                stacklevel=2,
            )

        cls._metrics[name] = metric_class

    @classmethod
    def create(cls, name: str, **kwargs: Any) -> Metric:
        """
        Create a metric instance from its registered name.

        Args:
            name: Registered metric name (e.g., "qed", "tanimoto_similarity")
            **kwargs: Arguments to pass to metric constructor

        Returns:
            Instantiated metric object

        Raises:
            ValueError: If metric name is not registered
        """
        if name not in cls._metrics:
            available = list(cls._metrics.keys())
            raise ValueError(
                f"Unknown metric: '{name}'. Available metrics: {available}"
            )

        metric_class = cls._metrics[name]
        try:
            return metric_class(**kwargs)
        except TypeError as e:
            raise TypeError(
                f"Failed to create metric '{name}' with kwargs {kwargs}: {e}"
            ) from e

    @classmethod
    def list_metrics(cls) -> list[str]:
        """
        Get list of all registered metric names.

        Returns:
            List of registered metric names
        """
        return list(cls._metrics.keys())

    @classmethod
    def is_registered(cls, name: str) -> bool:
        """
        Check if a metric is registered.

        Args:
            name: Metric name to check

        Returns:
            True if metric is registered, False otherwise
        """
        return name in cls._metrics

    @classmethod
    def clear(cls) -> None:
        """
        Clear all registered metrics.

        Primarily useful for testing. Use with caution.
        """
        cls._metrics.clear()
