"""
Molecular metrics for REINVENT RL reward functions.

This module provides a registry-based system for computing molecular properties
and similarities. Metrics are automatically registered on import and can be
instantiated from configuration.

Usage:
    from mango.RL.metrics import MetricRegistry

    # List available metrics
    print(MetricRegistry.list_metrics())

    # Create a metric from config
    metric = MetricRegistry.create("qed")
    scores = metric.compute(smiles_list)

To add a new metric:
    1. Create a class inheriting from Metric or BatchMetric
    2. Implement compute() and name property
    3. Import it in this __init__.py
    4. Register it with MetricRegistry.register()
"""

# Import metric modules to trigger registration
from . import custom, descriptors, similarity
from .base import BatchMetric, Metric
from .registry import MetricRegistry

# Auto-register all metrics from submodules
# This happens when the modules are imported

__all__ = [
    "Metric",
    "BatchMetric",
    "MetricRegistry",
]
