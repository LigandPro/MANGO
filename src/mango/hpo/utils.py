"""Utilities for Optuna-driven RL parameter search."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Protocol

from mango.RL.config import RLTrainingConfig
from omegaconf import OmegaConf
import csv


class TrialLike(Protocol):
    """Subset of the Optuna trial API used by the search helpers."""

    def suggest_float(
        self,
        name: str,
        low: float,
        high: float,
        *,
        log: bool = False,
        step: float | None = None,
    ) -> float: ...

    def suggest_int(
        self,
        name: str,
        low: int,
        high: int,
        *,
        log: bool = False,
        step: int = 1,
    ) -> int: ...

    def suggest_categorical(self, name: str, choices: list[Any]) -> Any: ...


def load_search_config(path: str) -> dict[str, Any]:
    """Load a YAML search config into a plain dictionary."""
    cfg = OmegaConf.load(path)
    raw = OmegaConf.to_container(cfg, resolve=True)
    if not isinstance(raw, dict):
        raise ValueError(f"Expected mapping YAML at '{path}', got: {type(raw)}")
    return raw


def _ensure_mapping(raw: Any, field_name: str) -> dict[str, Any]:
    """Validate that a value is a mapping."""
    if not isinstance(raw, dict):
        raise ValueError(f"'{field_name}' must be a mapping.")
    return raw


def _validate_string_list(raw: Any, field_name: str) -> list[str]:
    """Validate a list of strings."""
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise ValueError(f"'{field_name}' must be a list of strings.")
    values: list[str] = []
    for index, item in enumerate(raw):
        if not isinstance(item, str):
            raise ValueError(
                f"'{field_name}[{index}]' must be a string, got: {type(item)}"
            )
        values.append(item)
    return values


def _validate_existing_study_policy(raw: Any, *, fallback_resume: Any) -> str:
    """Normalize existing-study behavior with backward compatibility for resume."""
    if raw is None:
        if fallback_resume is None:
            return "fail"
        if not isinstance(fallback_resume, bool):
            raise ValueError("'execution.resume' must be boolean.")
        return "resume" if fallback_resume else "fail"
    if not isinstance(raw, str):
        raise ValueError(
            "'execution.if_exists' must be one of: 'fail', 'resume'."
        )
    normalized = raw.strip().lower()
    if normalized not in {"fail", "resume"}:
        raise ValueError(
            "'execution.if_exists' must be one of: 'fail', 'resume'."
        )
    return normalized


def _validate_enqueue_trials(
    raw: Any,
    *,
    parameter_definitions: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Validate user-specified Optuna trials to enqueue before optimization."""
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise ValueError("'search.enqueue_trials' must be a list of mappings.")

    parameter_by_name = {
        str(parameter["name"]): parameter for parameter in parameter_definitions
    }
    validated: list[dict[str, Any]] = []
    for trial_index, trial_params in enumerate(raw):
        if not isinstance(trial_params, dict):
            raise ValueError(
                f"'search.enqueue_trials[{trial_index}]' must be a mapping."
            )
        normalized_trial: dict[str, Any] = {}
        for name, value in trial_params.items():
            if not isinstance(name, str) or not name:
                raise ValueError(
                    f"'search.enqueue_trials[{trial_index}]' contains an invalid parameter name."
                )
            if name not in parameter_by_name:
                raise ValueError(
                    f"'search.enqueue_trials[{trial_index}]' contains unknown "
                    f"parameter '{name}'."
                )
            parameter = parameter_by_name[name]
            param_type = parameter["type"]
            if param_type in {"float", "int"}:
                if not isinstance(value, (int, float)) or isinstance(value, bool):
                    raise ValueError(
                        f"'search.enqueue_trials[{trial_index}].{name}' must be numeric."
                    )
                low = float(parameter["low"])
                high = float(parameter["high"])
                numeric_value = float(value)
                if numeric_value < low or numeric_value > high:
                    raise ValueError(
                        f"'search.enqueue_trials[{trial_index}].{name}'={value} "
                        f"is outside [{low}, {high}]."
                    )
                normalized_trial[name] = (
                    int(value) if param_type == "int" else float(value)
                )
                continue

            choices = list(parameter["choices"])
            if value not in choices:
                raise ValueError(
                    f"'search.enqueue_trials[{trial_index}].{name}'={value!r} "
                    f"is not one of {choices!r}."
                )
            normalized_trial[name] = value
        validated.append(normalized_trial)
    return validated


def _validate_objective_metrics(raw: Any) -> list[dict[str, Any]]:
    """Validate explicit multi-metric objective definitions."""
    if not isinstance(raw, list) or not raw:
        raise ValueError("'objective.metrics' must be a non-empty list.")

    validated: list[dict[str, Any]] = []
    seen_names: set[str] = set()
    for index, item in enumerate(raw):
        if not isinstance(item, dict):
            raise ValueError(f"'objective.metrics[{index}]' must be a mapping.")
        name = item.get("name")
        if not isinstance(name, str) or not name:
            raise ValueError(
                f"'objective.metrics[{index}].name' must be a non-empty string."
            )
        if name in seen_names:
            raise ValueError(f"Objective metric '{name}' is duplicated.")
        seen_names.add(name)
        direction = item.get("direction", "maximize")
        if direction not in {"maximize", "minimize"}:
            raise ValueError(
                f"'objective.metrics[{index}].direction' must be 'maximize' or 'minimize'."
            )
        value_mode = item.get("value_mode", "best")
        if value_mode not in {"best", "last", "first_step_at_or_above", "auc"}:
            raise ValueError(
                f"'objective.metrics[{index}].value_mode' must be 'best', 'last', "
                "'first_step_at_or_above', or 'auc'."
            )
        threshold = item.get("threshold")
        if value_mode == "first_step_at_or_above" and not isinstance(
            threshold, (int, float)
        ):
            raise ValueError(
                f"'objective.metrics[{index}].threshold' must be numeric when "
                "value_mode='first_step_at_or_above'."
            )
        not_reached_value = item.get("not_reached_value")
        if not_reached_value is not None and not isinstance(
            not_reached_value, (int, float)
        ):
            raise ValueError(
                f"'objective.metrics[{index}].not_reached_value' must be numeric "
                "when provided."
            )
        weight = item.get("weight", 1.0)
        if not isinstance(weight, (int, float)):
            raise ValueError(
                f"'objective.metrics[{index}].weight' must be numeric when provided."
            )
        validated_metric = {
            "name": name,
            "direction": direction,
            "value_mode": value_mode,
            "weight": float(weight),
        }
        if threshold is not None:
            validated_metric["threshold"] = float(threshold)
        if not_reached_value is not None:
            validated_metric["not_reached_value"] = float(not_reached_value)
        validated.append(validated_metric)
    return validated


def validate_objective_config(raw: Any) -> dict[str, Any]:
    """Validate and normalize objective config with backward compatibility."""
    objective = _ensure_mapping(raw, "objective")

    metrics_raw = objective.get("metrics")
    if metrics_raw is None:
        metric = objective.get("metric")
        if not isinstance(metric, str) or not metric:
            raise ValueError(
                "'objective.metric' must be a non-empty string when 'objective.metrics' is not provided."
            )
        direction = objective.get("direction", "maximize")
        if direction not in {"maximize", "minimize"}:
            raise ValueError("'objective.direction' must be 'maximize' or 'minimize'.")
        value_mode = objective.get("value_mode", "best")
        metric_config = {
            "name": metric,
            "direction": direction,
            "value_mode": value_mode,
        }
        if "threshold" in objective:
            metric_config["threshold"] = objective["threshold"]
        if "not_reached_value" in objective:
            metric_config["not_reached_value"] = objective["not_reached_value"]
        metrics = _validate_objective_metrics([metric_config])
        aggregation = "single"
    else:
        metrics = _validate_objective_metrics(metrics_raw)
        aggregation = objective.get(
            "aggregation",
            "single" if len(metrics) == 1 else "weighted_arithmetic_mean",
        )

    supported_aggregations = {
        "single",
        "arithmetic_mean",
        "weighted_arithmetic_mean",
        "geometric_mean",
        "weighted_geometric_mean",
        "weighted_sum",
    }
    if aggregation not in supported_aggregations:
        raise ValueError(
            "'objective.aggregation' must be one of: 'single', "
            "'arithmetic_mean', 'weighted_arithmetic_mean', "
            "'geometric_mean', 'weighted_geometric_mean'."
        )
    if aggregation == "single" and len(metrics) != 1:
        raise ValueError(
            "'objective.aggregation=single' requires exactly one objective metric."
        )
    if aggregation in {"geometric_mean", "weighted_geometric_mean"}:
        minimize_metrics = [
            item["name"] for item in metrics if item["direction"] != "maximize"
        ]
        if minimize_metrics:
            raise ValueError(
                "Geometric objective aggregation currently supports only "
                "metrics with direction='maximize'. "
                f"Got minimize metrics: {minimize_metrics}"
            )

    report_metrics = _validate_string_list(
        objective.get("report_metrics", objective.get("additional_metrics", [])),
        "objective.report_metrics",
    )
    metric_names = {item["name"] for item in metrics}
    report_metrics = [metric for metric in report_metrics if metric not in metric_names]
    seed_aggregation = objective.get("seed_aggregation", "median")
    if seed_aggregation not in {"mean", "median", "min", "max"}:
        raise ValueError(
            "'objective.seed_aggregation' must be one of: 'mean', 'median', 'min', 'max'."
        )

    primary_metric = metrics[0]["name"]
    normalized_aggregation = (
        "weighted_arithmetic_mean" if aggregation == "weighted_sum" else aggregation
    )
    study_direction = (
        metrics[0]["direction"] if normalized_aggregation == "single" else "maximize"
    )
    return {
        "metrics": metrics,
        "aggregation": normalized_aggregation,
        "report_metrics": report_metrics,
        "seed_aggregation": seed_aggregation,
        "primary_metric": primary_metric,
        "study_direction": study_direction,
    }


def _flatten_config_paths(raw: Any, prefix: str = "") -> set[str]:
    """Collect dot-notation paths for nested mapping/list values."""
    paths: set[str] = set()
    if isinstance(raw, dict):
        for key, value in raw.items():
            if not isinstance(key, str):
                continue
            path = f"{prefix}.{key}" if prefix else key
            paths.add(path)
            paths.update(_flatten_config_paths(value, path))
        return paths
    if isinstance(raw, list):
        for index, value in enumerate(raw):
            path = f"{prefix}[{index}]"
            paths.add(path)
            paths.update(_flatten_config_paths(value, path))
    return paths


def _extract_override_path(override: str, *, field_name: str) -> str:
    """Extract the dotlist key from one override string."""
    key, separator, _value = override.partition("=")
    if separator != "=":
        raise ValueError(f"'{field_name}' entries must use KEY=VALUE syntax.")
    normalized = key.strip()
    if not normalized:
        raise ValueError(f"'{field_name}' entries must include a non-empty key.")
    return normalized


def load_base_config(
    base_config_path: str, overrides: list[str] | None = None
) -> dict[str, Any]:
    """Load a base RL config and apply dotlist overrides."""
    cfg = OmegaConf.structured(RLTrainingConfig)
    cfg = OmegaConf.merge(cfg, OmegaConf.load(base_config_path))
    if overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(overrides))
    raw = OmegaConf.to_container(cfg, resolve=True)
    if not isinstance(raw, dict):
        raise ValueError(
            f"Expected mapping RL config at '{base_config_path}', got: {type(raw)}"
        )
    return raw


def load_reward_template_config(path: str) -> dict[str, Any]:
    """Load a reward YAML template into a plain dictionary."""
    raw = OmegaConf.to_container(OmegaConf.load(path), resolve=True)
    if not isinstance(raw, dict):
        raise ValueError(f"Expected mapping reward YAML at '{path}', got: {type(raw)}")
    return raw


def validate_parameter_definitions(
    base_config: dict[str, Any],
    parameters: list[dict[str, Any]],
    reward_config: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Validate search-space parameter specifications against the base config."""
    if not isinstance(parameters, list):
        raise ValueError("'parameters' must be a list.")
    if not parameters:
        return []

    known_paths = _flatten_config_paths(base_config)
    known_reward_paths = (
        _flatten_config_paths(reward_config) if reward_config is not None else set()
    )
    validated: list[dict[str, Any]] = []
    seen_names: set[str] = set()

    for index, item in enumerate(parameters):
        if not isinstance(item, dict):
            raise ValueError(f"'parameters[{index}]' must be a mapping.")
        name = item.get("name")
        param_type = item.get("type")
        target = item.get("target", "rl")
        if not isinstance(name, str) or not name:
            raise ValueError(f"'parameters[{index}].name' must be a non-empty string.")
        if name in seen_names:
            raise ValueError(f"Parameter '{name}' is duplicated.")
        seen_names.add(name)
        if target not in {"rl", "reward", "derived_reward"}:
            raise ValueError(
                f"'parameters[{index}].target' must be 'rl', 'reward', or 'derived_reward'."
            )
        config_path = item.get("config_path", name)
        if not isinstance(config_path, str) or not config_path:
            raise ValueError(
                f"'parameters[{index}].config_path' must be a non-empty string when provided."
            )
        if target == "rl":
            if config_path not in known_paths:
                raise ValueError(
                    f"Parameter path '{config_path}' is not present in the merged base config."
                )
        elif target == "reward":
            if reward_config is None:
                raise ValueError(
                    f"Reward parameter '{name}' requires 'experiment.reward_template'."
                )
            if config_path not in known_reward_paths:
                raise ValueError(
                    f"Reward parameter path '{config_path}' is not present in the reward template."
                )
        if not isinstance(param_type, str) or not param_type:
            raise ValueError(f"'parameters[{index}].type' must be a non-empty string.")

        validated_item = dict(item)
        validated_item["target"] = target
        validated_item["config_path"] = config_path
        if param_type == "float":
            low = item.get("low")
            high = item.get("high")
            if not isinstance(low, (float, int)) or not isinstance(high, (float, int)):
                raise ValueError(
                    f"'parameters[{index}]' float parameters require numeric 'low' and 'high'."
                )
            if float(low) > float(high):
                raise ValueError(f"Float parameter '{name}' has low > high.")
            log = item.get("log", False)
            if not isinstance(log, bool):
                raise ValueError(
                    f"Float parameter '{name}' field 'log' must be boolean."
                )
            if log and (float(low) <= 0 or float(high) <= 0):
                raise ValueError(
                    f"Float parameter '{name}' uses log scale but has non-positive bounds."
                )
            step = item.get("step")
            if step is not None and not isinstance(step, (float, int)):
                raise ValueError(
                    f"Float parameter '{name}' field 'step' must be numeric when provided."
                )
        elif param_type == "int":
            low = item.get("low")
            high = item.get("high")
            if not isinstance(low, int) or not isinstance(high, int):
                raise ValueError(
                    f"'parameters[{index}]' int parameters require integer 'low' and 'high'."
                )
            if low > high:
                raise ValueError(f"Int parameter '{name}' has low > high.")
            step = item.get("step", 1)
            if not isinstance(step, int) or step < 1:
                raise ValueError(f"Int parameter '{name}' requires step >= 1.")
            log = item.get("log", False)
            if not isinstance(log, bool):
                raise ValueError(f"Int parameter '{name}' field 'log' must be boolean.")
            if log and (low <= 0 or high <= 0):
                raise ValueError(
                    f"Int parameter '{name}' uses log scale but has non-positive bounds."
                )
        elif param_type == "categorical":
            choices = item.get("choices")
            if not isinstance(choices, list) or not choices:
                raise ValueError(f"Categorical parameter '{name}' requires 'choices'.")
        elif param_type == "bool":
            validated_item["choices"] = [True, False]
        else:
            raise ValueError(f"Parameter '{name}' has unsupported type '{param_type}'.")

        validated.append(validated_item)

    return validated


def validate_reward_normalization_groups(
    raw: Any,
    *,
    reward_config: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    """Validate optional post-sampling normalization groups for reward params."""
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise ValueError("'experiment.reward_normalization_groups' must be a list.")
    if reward_config is None:
        raise ValueError(
            "'experiment.reward_normalization_groups' requires 'experiment.reward_template'."
        )

    known_reward_paths = _flatten_config_paths(reward_config)
    validated: list[dict[str, Any]] = []
    seen_group_names: set[str] = set()
    for index, item in enumerate(raw):
        if not isinstance(item, dict):
            raise ValueError(
                f"'experiment.reward_normalization_groups[{index}]' must be a mapping."
            )
        name = item.get("name", f"group_{index}")
        if not isinstance(name, str) or not name:
            raise ValueError(
                f"'experiment.reward_normalization_groups[{index}].name' must be a non-empty string."
            )
        if name in seen_group_names:
            raise ValueError(f"Reward normalization group '{name}' is duplicated.")
        seen_group_names.add(name)

        config_paths = item.get("config_paths")
        if not isinstance(config_paths, list) or not config_paths:
            raise ValueError(
                f"'experiment.reward_normalization_groups[{index}].config_paths' must be a non-empty list."
            )
        normalized_paths: list[str] = []
        for path_index, config_path in enumerate(config_paths):
            if not isinstance(config_path, str) or not config_path:
                raise ValueError(
                    f"'experiment.reward_normalization_groups[{index}].config_paths[{path_index}]' "
                    "must be a non-empty string."
                )
            if config_path not in known_reward_paths:
                raise ValueError(
                    f"Reward normalization path '{config_path}' is not present in the reward template."
                )
            normalized_paths.append(config_path)

        total = item.get("total", 1.0)
        if not isinstance(total, (int, float)) or float(total) <= 0:
            raise ValueError(
                f"'experiment.reward_normalization_groups[{index}].total' must be a positive number."
            )

        validated.append(
            {
                "name": name,
                "config_paths": normalized_paths,
                "total": float(total),
            }
        )
    return validated


def validate_derived_reward_parameters(
    raw: Any,
    *,
    parameter_definitions: list[dict[str, Any]],
    reward_config: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    """Validate derived reward-override definitions."""
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise ValueError("'experiment.derived_reward_parameters' must be a list.")
    if reward_config is None:
        raise ValueError(
            "'experiment.derived_reward_parameters' requires 'experiment.reward_template'."
        )

    parameter_names = {item["name"] for item in parameter_definitions}
    known_reward_paths = _flatten_config_paths(reward_config)
    validated: list[dict[str, Any]] = []
    seen_names: set[str] = set()

    for index, item in enumerate(raw):
        if not isinstance(item, dict):
            raise ValueError(
                f"'experiment.derived_reward_parameters[{index}]' must be a mapping."
            )
        name = item.get("name", f"derived_reward_{index}")
        if not isinstance(name, str) or not name:
            raise ValueError(
                f"'experiment.derived_reward_parameters[{index}].name' must be a non-empty string."
            )
        if name in seen_names:
            raise ValueError(f"Derived reward parameter group '{name}' is duplicated.")
        seen_names.add(name)

        derived_type = item.get("type")
        if derived_type != "stage3_weight_split":
            raise ValueError(
                f"'experiment.derived_reward_parameters[{index}].type' must be 'stage3_weight_split'."
            )

        mass_parameter = item.get("mass_parameter")
        scaffold_fraction_parameter = item.get("scaffold_fraction_parameter")
        for field_name, parameter_name in [
            ("mass_parameter", mass_parameter),
            ("scaffold_fraction_parameter", scaffold_fraction_parameter),
        ]:
            if not isinstance(parameter_name, str) or not parameter_name:
                raise ValueError(
                    f"'experiment.derived_reward_parameters[{index}].{field_name}' "
                    "must be a non-empty string."
                )
            if parameter_name not in parameter_names:
                raise ValueError(
                    f"Derived reward group '{name}' references unknown parameter '{parameter_name}'."
                )

        target_paths = item.get("target_paths")
        if not isinstance(target_paths, dict):
            raise ValueError(
                f"'experiment.derived_reward_parameters[{index}].target_paths' must be a mapping."
            )
        required_targets = {"tanimoto", "scaffold", "sub_dissim"}
        if set(target_paths) != required_targets:
            raise ValueError(
                f"'experiment.derived_reward_parameters[{index}].target_paths' "
                "must contain exactly: tanimoto, scaffold, sub_dissim."
            )
        validated_target_paths: dict[str, str] = {}
        for target_name in sorted(required_targets):
            target_path = target_paths[target_name]
            if not isinstance(target_path, str) or not target_path:
                raise ValueError(
                    f"'experiment.derived_reward_parameters[{index}].target_paths.{target_name}' "
                    "must be a non-empty string."
                )
            if target_path not in known_reward_paths:
                raise ValueError(
                    f"Derived reward target path '{target_path}' is not present in the reward template."
                )
            validated_target_paths[target_name] = target_path

        validated.append(
            {
                "name": name,
                "type": derived_type,
                "mass_parameter": mass_parameter,
                "scaffold_fraction_parameter": scaffold_fraction_parameter,
                "target_paths": validated_target_paths,
            }
        )
    return validated


def validate_setup_choices(setup_choices: Any) -> list[dict[str, Any]]:
    """Validate linked override bundles sampled as one categorical choice."""
    if setup_choices is None:
        return []
    if not isinstance(setup_choices, list):
        raise ValueError("'setup_choices' must be a list.")

    validated: list[dict[str, Any]] = []
    seen_names: set[str] = set()
    for index, item in enumerate(setup_choices):
        if not isinstance(item, dict):
            raise ValueError(f"'setup_choices[{index}]' must be a mapping.")
        name = item.get("name")
        if not isinstance(name, str) or not name:
            raise ValueError(
                f"'setup_choices[{index}].name' must be a non-empty string."
            )
        if name in seen_names:
            raise ValueError(f"Setup choice '{name}' is duplicated.")
        seen_names.add(name)
        overrides = _validate_string_list(
            item.get("overrides", []),
            f"setup_choices[{index}].overrides",
        )
        if not overrides:
            raise ValueError(f"Setup choice '{name}' requires at least one override.")
        validated.append({"name": name, "overrides": overrides})
    return validated


def validate_setup_choices_against_base_config(
    *,
    base_config: dict[str, Any],
    setup_choices: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Ensure setup-choice overrides only target known config paths."""
    known_paths = _flatten_config_paths(base_config)
    validated: list[dict[str, Any]] = []
    for item in setup_choices:
        overrides = list(item["overrides"])
        for override in overrides:
            override_path = _extract_override_path(
                override,
                field_name=f"setup choice '{item['name']}' overrides",
            )
            if override_path not in known_paths:
                raise ValueError(
                    f"Setup choice '{item['name']}' override path "
                    f"'{override_path}' is not present in the merged base config."
                )
        validated.append({"name": item["name"], "overrides": overrides})
    return validated


def parse_search_config(path: str) -> dict[str, Any]:
    """Load and validate the top-level parameter-search config."""
    cfg = load_search_config(path)

    experiment = _ensure_mapping(cfg.get("experiment"), "experiment")
    base_config = experiment.get("base_config")
    if not isinstance(base_config, str) or not base_config:
        raise ValueError("'experiment.base_config' must be a non-empty string.")
    if not Path(base_config).exists():
        raise ValueError(f"Base config does not exist: {base_config}")
    base_overrides = _validate_string_list(
        experiment.get("base_overrides", []),
        "experiment.base_overrides",
    )
    reward_template = experiment.get("reward_template")
    if reward_template is not None and (
        not isinstance(reward_template, str) or not reward_template
    ):
        raise ValueError("'experiment.reward_template' must be a non-empty string.")
    if isinstance(reward_template, str) and not Path(reward_template).exists():
        raise ValueError(f"Reward template does not exist: {reward_template}")

    merged_base = load_base_config(base_config, base_overrides)
    reward_template_config = (
        load_reward_template_config(reward_template)
        if isinstance(reward_template, str)
        else None
    )
    reward_normalization_groups = validate_reward_normalization_groups(
        experiment.get("reward_normalization_groups"),
        reward_config=reward_template_config,
    )

    objective = validate_objective_config(cfg.get("objective"))

    search = _ensure_mapping(cfg.get("search"), "search")
    study_name = search.get("study_name", "rl_parameter_search")
    if not isinstance(study_name, str) or not study_name:
        raise ValueError("'search.study_name' must be a non-empty string.")
    n_trials = search.get("n_trials")
    if not isinstance(n_trials, int) or n_trials < 1:
        raise ValueError("'search.n_trials' must be an integer >= 1.")
    timeout = search.get("timeout")
    if timeout is not None and (not isinstance(timeout, int) or timeout < 1):
        raise ValueError("'search.timeout' must be null or an integer >= 1.")
    target_complete_trials = search.get("target_complete_trials")
    if target_complete_trials is not None and (
        not isinstance(target_complete_trials, int) or target_complete_trials < 1
    ):
        raise ValueError(
            "'search.target_complete_trials' must be null or an integer >= 1."
        )
    max_trial_attempts = search.get("max_trial_attempts")
    if max_trial_attempts is not None and (
        not isinstance(max_trial_attempts, int) or max_trial_attempts < 1
    ):
        raise ValueError("'search.max_trial_attempts' must be null or an integer >= 1.")
    if (
        target_complete_trials is not None
        and max_trial_attempts is not None
        and max_trial_attempts < target_complete_trials
    ):
        raise ValueError(
            "'search.max_trial_attempts' must be >= 'search.target_complete_trials'."
        )
    seed = search.get("seed")
    if seed is not None and not isinstance(seed, int):
        raise ValueError("'search.seed' must be null or an integer.")
    sampler = _ensure_mapping(search.get("sampler", {"name": "tpe"}), "search.sampler")
    sampler_name = sampler.get("name", "tpe")
    if sampler_name not in {"tpe", "random"}:
        raise ValueError("'search.sampler.name' must be 'tpe' or 'random'.")
    pruner = _ensure_mapping(search.get("pruner", {"name": "none"}), "search.pruner")
    pruner_name = pruner.get("name", "none")
    if pruner_name not in {"none", "median"}:
        raise ValueError("'search.pruner.name' must be 'none' or 'median'.")

    execution = _ensure_mapping(cfg.get("execution"), "execution")
    python_module = execution.get("python_module", "mango.rl_cli")
    if not isinstance(python_module, str) or not python_module:
        raise ValueError("'execution.python_module' must be a non-empty string.")
    if python_module in ("litr.rl_cli", "litr.RL.reinvent_rl_train", "litr.RL.curriculum_train"):
        python_module = "mango.rl_cli"
    parallel_trials = execution.get("parallel_trials", 1)
    if not isinstance(parallel_trials, int) or parallel_trials < 1:
        raise ValueError("'execution.parallel_trials' must be an integer >= 1.")
    parallel_seeds = execution.get("parallel_seeds", 1)
    if not isinstance(parallel_seeds, int) or parallel_seeds < 1:
        raise ValueError("'execution.parallel_seeds' must be an integer >= 1.")
    gpu_ids = _validate_string_list(execution.get("gpu_ids"), "execution.gpu_ids")
    fail_on_missing_metric = execution.get("fail_on_missing_metric", True)
    if not isinstance(fail_on_missing_metric, bool):
        raise ValueError("'execution.fail_on_missing_metric' must be boolean.")
    seeds_raw = execution.get("seeds")
    if seeds_raw is None:
        seeds: list[int | None] = [None]
    else:
        if not isinstance(seeds_raw, list) or not seeds_raw:
            raise ValueError("'execution.seeds' must be a non-empty list of integers.")
        seeds = []
        for index, seed_item in enumerate(seeds_raw):
            if not isinstance(seed_item, int) or isinstance(seed_item, bool):
                raise ValueError(f"'execution.seeds[{index}]' must be an integer.")
            seeds.append(seed_item)
    if parallel_seeds > len(seeds):
        raise ValueError(
            "'execution.parallel_seeds' cannot exceed the number of seeds."
        )
    if_exists = _validate_existing_study_policy(
        execution.get("if_exists"),
        fallback_resume=execution.get("resume"),
    )

    artifacts = _ensure_mapping(cfg.get("artifacts"), "artifacts")
    output_root = artifacts.get("output_root")
    if not isinstance(output_root, str) or not output_root:
        raise ValueError("'artifacts.output_root' must be a non-empty string.")

    parameters = validate_parameter_definitions(
        merged_base,
        cfg.get("parameters", []),
        reward_template_config,
    )
    derived_reward_parameters = validate_derived_reward_parameters(
        experiment.get("derived_reward_parameters"),
        parameter_definitions=parameters,
        reward_config=reward_template_config,
    )
    setup_choices = validate_setup_choices(cfg.get("setup_choices"))
    setup_choices = validate_setup_choices_against_base_config(
        base_config=merged_base,
        setup_choices=setup_choices,
    )
    if not parameters and not setup_choices:
        raise ValueError(
            "At least one entry in 'parameters' or 'setup_choices' is required."
        )
    enqueue_trials = _validate_enqueue_trials(
        search.get("enqueue_trials"),
        parameter_definitions=parameters,
    )

    return {
        "experiment": {
            "base_config": base_config,
            "base_overrides": base_overrides,
            "reward_template": reward_template,
            "reward_template_config": reward_template_config,
            "reward_normalization_groups": reward_normalization_groups,
            "derived_reward_parameters": derived_reward_parameters,
        },
        "objective": {
            "metrics": objective["metrics"],
            "aggregation": objective["aggregation"],
            "report_metrics": objective["report_metrics"],
            "seed_aggregation": objective["seed_aggregation"],
            "primary_metric": objective["primary_metric"],
            "study_direction": objective["study_direction"],
        },
        "search": {
            "study_name": study_name,
            "n_trials": n_trials,
            "timeout": timeout,
            "seed": seed,
            "sampler": {"name": sampler_name},
            "pruner": {"name": pruner_name},
            "enqueue_trials": enqueue_trials,
            "target_complete_trials": target_complete_trials,
            "max_trial_attempts": max_trial_attempts,
        },
        "source": {
            "search_config_path": str(Path(path).resolve()),
        },
        "execution": {
            "python_module": python_module,
            "parallel_trials": parallel_trials,
            "parallel_seeds": parallel_seeds,
            "gpu_ids": gpu_ids,
            "fail_on_missing_metric": fail_on_missing_metric,
            "seeds": seeds,
            "if_exists": if_exists,
        },
        "artifacts": {
            "output_root": output_root,
            "save_trials_csv": bool(artifacts.get("save_trials_csv", True)),
            "save_best_params_yaml": bool(artifacts.get("save_best_params_yaml", True)),
            "save_study_summary_json": bool(
                artifacts.get("save_study_summary_json", True)
            ),
        },
        "parameters": parameters,
        "setup_choices": setup_choices,
        "merged_base_config": merged_base,
    }


def sample_parameter(trial: TrialLike, parameter: dict[str, Any]) -> Any:
    """Sample one parameter definition from a trial object."""
    name = parameter["name"]
    param_type = parameter["type"]

    if param_type == "float":
        step = parameter.get("step")
        kwargs: dict[str, Any] = {"log": parameter.get("log", False)}
        if step is not None:
            kwargs["step"] = float(step)
        return trial.suggest_float(
            name,
            float(parameter["low"]),
            float(parameter["high"]),
            **kwargs,
        )
    if param_type == "int":
        return trial.suggest_int(
            name,
            int(parameter["low"]),
            int(parameter["high"]),
            log=parameter.get("log", False),
            step=int(parameter.get("step", 1)),
        )
    choices = list(parameter["choices"])
    return trial.suggest_categorical(name, choices)


def build_parallel_trial_env(
    *,
    trial_number: int,
    parallel_trials: int,
    configured_gpu_ids: list[str],
    visible_devices: str | None = None,
) -> dict[str, str] | None:
    """Build per-trial environment overrides for parallel GPU trials.

    Optuna's ``n_jobs`` runs objective calls in parallel, but it does not know
    how to partition GPUs between subprocesses. When multiple RL trials are
    launched in one Slurm allocation, assign each trial to a single visible GPU.
    """
    if parallel_trials <= 1:
        return None

    if configured_gpu_ids:
        gpu_ids = configured_gpu_ids
    elif visible_devices:
        gpu_ids = [item.strip() for item in visible_devices.split(",") if item.strip()]
    else:
        gpu_ids = [str(index) for index in range(parallel_trials)]

    if len(gpu_ids) < parallel_trials:
        raise ValueError(
            "'execution.parallel_trials' is larger than the available GPU ids. "
            f"parallel_trials={parallel_trials}, gpu_ids={gpu_ids}"
        )

    slot = trial_number % parallel_trials
    return {"CUDA_VISIBLE_DEVICES": gpu_ids[slot]}


def format_override_value(value: Any) -> str:
    """Format a Python value into an OmegaConf-compatible dotlist literal."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, str):
        return value
    return json.dumps(value, separators=(",", ":"))


def build_trial_overrides(
    *,
    base_overrides: list[str],
    sampled_params: dict[str, Any],
    setup_overrides: list[str] | None,
    trial_number: int,
    study_name: str,
    output_root: Path,
    run_name: str | None = None,
) -> tuple[list[str], Path, Path, str]:
    """Create full override list and derived paths for one trial run."""
    trial_dir = output_root / study_name / f"trial_{trial_number:04d}"
    if run_name is None:
        run_dir = trial_dir
        experiment_name = f"{study_name}_trial_{trial_number:04d}"
    else:
        run_dir = trial_dir / run_name
        experiment_name = f"{study_name}_trial_{trial_number:04d}_{run_name}"
    output_dir = run_dir / "output"
    log_dir = run_dir / "logs"

    overrides = list(base_overrides)
    if setup_overrides:
        overrides.extend(setup_overrides)
    overrides.extend(
        [
            f"training.output_dir={output_dir}",
            f"training.log_dir={log_dir}",
            f"training.experiment_name={experiment_name}",
        ]
    )
    for name, value in sampled_params.items():
        overrides.append(f"{name}={format_override_value(value)}")

    return overrides, output_dir, log_dir, experiment_name


def split_sampled_parameters(
    *,
    sampled_params: dict[str, Any],
    parameter_definitions: list[dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Split sampled values into RL-config overrides and reward-template overrides."""
    definitions_by_name = {item["name"]: item for item in parameter_definitions}
    rl_params: dict[str, Any] = {}
    reward_params: dict[str, Any] = {}
    for sampled_name, value in sampled_params.items():
        definition = definitions_by_name[sampled_name]
        config_path = definition.get("config_path", sampled_name)
        if definition.get("target", "rl") == "reward":
            reward_params[config_path] = value
        elif definition.get("target", "rl") == "rl":
            rl_params[config_path] = value
    return rl_params, reward_params


def build_derived_reward_overrides(
    *,
    sampled_params: dict[str, Any],
    derived_reward_parameters: list[dict[str, Any]],
) -> dict[str, Any]:
    """Build reward overrides from derived sampled parameters."""
    overrides: dict[str, Any] = {}
    for item in derived_reward_parameters:
        if item["type"] != "stage3_weight_split":
            raise ValueError(
                f"Unsupported derived reward parameter type: {item['type']}"
            )
        mass = float(sampled_params[item["mass_parameter"]])
        scaffold_fraction = float(sampled_params[item["scaffold_fraction_parameter"]])
        if not 0.0 <= mass <= 1.0:
            raise ValueError(
                f"Derived reward mass '{item['mass_parameter']}' must be in [0, 1], got {mass}."
            )
        if not 0.0 <= scaffold_fraction <= 1.0:
            raise ValueError(
                "Derived reward scaffold fraction "
                f"'{item['scaffold_fraction_parameter']}' must be in [0, 1], "
                f"got {scaffold_fraction}."
            )
        target_paths = item["target_paths"]
        overrides[target_paths["tanimoto"]] = 1.0 - mass
        overrides[target_paths["scaffold"]] = mass * scaffold_fraction
        overrides[target_paths["sub_dissim"]] = mass * (1.0 - scaffold_fraction)
    return overrides


def render_reward_template(
    *,
    template_path: str,
    overrides: dict[str, Any],
    output_path: Path,
) -> Path:
    """Render one per-trial reward YAML with sampled reward overrides."""
    cfg = OmegaConf.load(template_path)
    for config_path, value in overrides.items():
        OmegaConf.update(cfg, config_path, value, merge=False)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, output_path)
    return output_path


def normalize_reward_overrides(
    *,
    reward_template_config: dict[str, Any],
    overrides: dict[str, Any],
    normalization_groups: list[dict[str, Any]],
) -> dict[str, Any]:
    """Normalize configured groups of reward override values to a target total."""
    if not normalization_groups:
        return dict(overrides)

    cfg = OmegaConf.create(reward_template_config)
    for config_path, value in overrides.items():
        OmegaConf.update(cfg, config_path, value, merge=False)

    normalized = dict(overrides)
    for group in normalization_groups:
        config_paths = group["config_paths"]
        total = float(group["total"])
        values = [
            float(OmegaConf.select(cfg, config_path)) for config_path in config_paths
        ]
        group_sum = sum(values)
        if group_sum <= 0:
            raise ValueError(
                f"Reward normalization group '{group['name']}' has non-positive sum: {group_sum}"
            )
        for config_path, value in zip(config_paths, values, strict=True):
            normalized_value = total * value / group_sum
            normalized[config_path] = normalized_value
            OmegaConf.update(cfg, config_path, normalized_value, merge=False)
    return normalized


def get_study_storage_path(*, output_root: Path, study_name: str) -> Path:
    """Return the persistent Optuna storage path for a study."""
    return output_root / study_name / "optuna_study.db"


def get_study_output_dir(*, output_root: Path, study_name: str) -> Path:
    """Return the directory containing one study's artifacts."""
    return output_root / study_name


def run_trial_subprocess(
    *,
    base_config_path: str,
    python_module: str,
    overrides: list[str],
    env: dict[str, str] | None,
    run_log_path: Path,
) -> None:
    """Run one RL training subprocess."""
    cmd = [
        sys.executable,
        "-m",
        python_module,
        "--config",
        base_config_path,
        "--overrides",
        *overrides,
    ]
    clean_env = dict(os.environ)
    if env is not None:
        clean_env.update(env)
    clean_env["PYTHONUNBUFFERED"] = "1"

    run_log_path.parent.mkdir(parents=True, exist_ok=True)
    with run_log_path.open("a", encoding="utf-8") as log_handle:
        proc = subprocess.Popen(
            cmd,
            env=clean_env,
            stdin=subprocess.DEVNULL,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
        )
        returncode = proc.wait()
    if returncode != 0:
        raise subprocess.CalledProcessError(returncode, cmd)


def find_metrics_file(log_dir: Path) -> Path | None:
    """Find the most recent CSV metrics file in a log dir."""
    metric_files = sorted(
        log_dir.rglob("metrics.csv"),
        key=lambda item: item.stat().st_mtime,
        reverse=True,
    )
    return metric_files[0] if metric_files else None


def _trapezoid_auc(points: list[tuple[int, float]]) -> float:
    """Compute trapezoidal area under a scalar curve."""
    if len(points) < 2:
        return 0.0
    total = 0.0
    for (left_step, left_value), (right_step, right_value) in zip(
        points[:-1],
        points[1:],
        strict=True,
    ):
        width = float(right_step - left_step)
        if width < 0:
            raise ValueError("CSV metric steps must be non-decreasing.")
        total += width * (float(left_value) + float(right_value)) / 2.0
    return float(total)


def extract_metric_from_csv(
    *,
    metrics_file: Path,
    metric_name: str,
    value_mode: str,
    direction: str = "maximize",
    threshold: float | None = None,
    not_reached_value: float | None = None,
) -> float:
    """Extract a scalar metric value from a CSV metrics file."""
    with metrics_file.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    points = [(int(row["step"]), float(row[metric_name])) for row in rows
              if row.get(metric_name) not in (None, "") and row.get("step") not in (None, "")]
    if not points:
        raise ValueError(f"Metric '{metric_name}' not found in {metrics_file}.")
    values = [value for _, value in points]
    if value_mode == "best":
        return float((min if direction == "minimize" else max)(values))
    if value_mode == "last":
        return values[-1]
    if value_mode == "auc":
        return _trapezoid_auc(points)
    if value_mode == "first_step_at_or_above":
        if threshold is None:
            raise ValueError("threshold is required for first_step_at_or_above")
        return float(next((step for step, value in points if value >= threshold),
                          not_reached_value if not_reached_value is not None else max(step for step, _ in points) + 1))
    raise ValueError(f"Unsupported value_mode '{value_mode}'.")


def extract_objective_metrics_from_csv(
    *,
    metrics_file: Path,
    metric_specs: list[dict[str, Any]],
) -> dict[str, float]:
    """Extract all objective metric values from one CSV metrics file."""
    values: dict[str, float] = {}
    for metric_spec in metric_specs:
        values[metric_spec["name"]] = extract_metric_from_csv(
            metrics_file=metrics_file,
            metric_name=metric_spec["name"],
            value_mode=metric_spec["value_mode"],
            direction=metric_spec["direction"],
            threshold=metric_spec.get("threshold"),
            not_reached_value=metric_spec.get("not_reached_value"),
        )
    return values


def aggregate_objective_metrics(
    *,
    metric_values: dict[str, float],
    metric_specs: list[dict[str, Any]],
    aggregation: str,
) -> float:
    """Convert raw metric values into the scalar Optuna objective."""
    if aggregation == "weighted_sum":
        aggregation = "weighted_arithmetic_mean"
    if aggregation == "single":
        return float(metric_values[metric_specs[0]["name"]])

    arithmetic_total = 0.0
    arithmetic_weight_total = 0.0
    geometric_log_total = 0.0
    geometric_weight_total = 0.0

    for metric_spec in metric_specs:
        raw_value = float(metric_values[metric_spec["name"]])
        signed_value = (
            raw_value if metric_spec["direction"] == "maximize" else -raw_value
        )
        weight = float(metric_spec["weight"])

        if aggregation == "arithmetic_mean":
            arithmetic_total += signed_value
            arithmetic_weight_total += 1.0
            continue
        if aggregation == "weighted_arithmetic_mean":
            arithmetic_total += weight * signed_value
            arithmetic_weight_total += weight
            continue
        if aggregation == "geometric_mean":
            if raw_value <= 0:
                raise ValueError(
                    f"Geometric aggregation requires positive metric values, got "
                    f"{raw_value} for '{metric_spec['name']}'."
                )
            geometric_log_total += math.log(raw_value)
            geometric_weight_total += 1.0
            continue
        if aggregation == "weighted_geometric_mean":
            if raw_value <= 0:
                raise ValueError(
                    f"Geometric aggregation requires positive metric values, got "
                    f"{raw_value} for '{metric_spec['name']}'."
                )
            geometric_log_total += weight * math.log(raw_value)
            geometric_weight_total += weight
            continue

    if aggregation in {"arithmetic_mean", "weighted_arithmetic_mean"}:
        if arithmetic_weight_total <= 0:
            raise ValueError(
                f"Arithmetic objective aggregation '{aggregation}' requires positive total weight."
            )
        return arithmetic_total / arithmetic_weight_total
    if aggregation in {"geometric_mean", "weighted_geometric_mean"}:
        if geometric_weight_total <= 0:
            raise ValueError(
                f"Geometric objective aggregation '{aggregation}' requires positive total weight."
            )
        return math.exp(geometric_log_total / geometric_weight_total)
    raise ValueError(f"Unsupported objective aggregation '{aggregation}'.")


def count_study_trial_states(study: Any) -> dict[str, int]:
    """Count Optuna trials by normalized state name."""
    counts = {
        "complete": 0,
        "fail": 0,
        "pruned": 0,
        "running": 0,
        "waiting": 0,
        "unknown": 0,
        "total": 0,
    }
    aliases = {
        "COMPLETE": "complete",
        "FAIL": "fail",
        "FAILED": "fail",
        "PRUNED": "pruned",
        "RUNNING": "running",
        "WAITING": "waiting",
    }
    for trial in getattr(study, "trials", []) or []:
        counts["total"] += 1
        state = getattr(trial, "state", None)
        raw_name = getattr(state, "name", state)
        key = aliases.get(
            str(raw_name).upper() if raw_name is not None else "", "unknown"
        )
        counts[key] += 1
    return counts


def resolve_max_trial_attempts(config: dict[str, Any]) -> int | None:
    """Return the attempt cap used when completion-aware search is enabled."""
    target_complete = config["search"].get("target_complete_trials")
    configured = config["search"].get("max_trial_attempts")
    if configured is not None:
        return int(configured)
    if target_complete is not None:
        return int(target_complete) * 3
    return None


def compute_optimize_n_trials(
    *, config: dict[str, Any], study: Any, if_exists: str
) -> int:
    """Compute how many Optuna trials this process is allowed to start.

    Legacy configs (no ``target_complete_trials``) keep the historical budget:
    ``n_trials`` on a fresh study, or the remaining number of executable trials
    on resume. Queued WAITING trials are included in ``study.optimize`` calls.

    Completion-aware configs request enough *attempts* to reach
    ``target_complete_trials`` COMPLETE trials, capped by ``max_trial_attempts``.
    RUNNING trials are left untouched and do not count as COMPLETE.
    """
    counts = count_study_trial_states(study)
    attempted = counts["total"] - counts["waiting"]
    target_complete = config["search"].get("target_complete_trials")
    if target_complete is None:
        target_total = int(config["search"]["n_trials"])
        if if_exists == "resume":
            return max(target_total - attempted, 0)
        return target_total

    remaining_complete = max(int(target_complete) - counts["complete"], 0)
    if remaining_complete <= 0:
        return 0
    max_attempts = resolve_max_trial_attempts(config)
    if max_attempts is None:
        return remaining_complete
    remaining_attempts = max(int(max_attempts) - attempted, 0)
    return remaining_attempts


def format_study_progress(
    *, config: dict[str, Any], study: Any, remaining_attempts: int
) -> str:
    """Build a human-readable study-status line for logs."""
    counts = count_study_trial_states(study)
    target_complete = config["search"].get("target_complete_trials")
    needed = (
        max(int(target_complete) - counts["complete"], 0)
        if target_complete is not None
        else None
    )
    lines = [
        (
            "Study status: "
            f"complete={counts['complete']} failed={counts['fail']} "
            f"pruned={counts['pruned']} running={counts['running']} "
            f"waiting={counts['waiting']} total={counts['total']}"
        )
    ]
    if target_complete is not None:
        lines.append(
            f"Need {needed} more COMPLETE trials "
            f"(target={target_complete}). Attempt budget this launch: {remaining_attempts}."
        )
        if counts["running"] > 0:
            lines.append(
                f"Leaving {counts['running']} RUNNING trial(s) untouched "
                "(not marked FAIL; they do not count as COMPLETE)."
            )
        max_attempts = resolve_max_trial_attempts(config)
        if remaining_attempts == 0 and needed:
            lines.append(
                f"Attempt safety limit reached "
                f"(max_trial_attempts={max_attempts}); not starting new trials."
            )
    return "\n".join(lines)


def get_best_trial_summary(study: Any) -> dict[str, Any] | None:
    """Return best-trial fields when the study has at least one completed trial."""
    try:
        return {
            "best_value": study.best_value,
            "best_params": study.best_params,
        }
    except ValueError:
        return None


def save_study_artifacts(
    *,
    study: Any,
    config: dict[str, Any],
    output_root: Path,
) -> None:
    """Persist summary artifacts for a completed study."""
    study_dir = output_root / config["search"]["study_name"]
    study_dir.mkdir(parents=True, exist_ok=True)

    if config["artifacts"]["save_trials_csv"]:
        df = study.trials_dataframe()
        df.to_csv(study_dir / "trials.csv", index=False)

    if config["artifacts"]["save_best_params_yaml"]:
        best_trial_summary = get_best_trial_summary(study)
        if best_trial_summary is not None:
            best_params_path = study_dir / "best_params.yaml"
            best_params_path.write_text(
                OmegaConf.to_yaml(OmegaConf.create(best_trial_summary["best_params"])),
                encoding="utf-8",
            )

    if config["artifacts"]["save_study_summary_json"]:
        best_trial_summary = get_best_trial_summary(study)
        summary = {
            "study_name": study.study_name,
            "best_value": (
                best_trial_summary["best_value"]
                if best_trial_summary is not None
                else None
            ),
            "best_params": (
                best_trial_summary["best_params"]
                if best_trial_summary is not None
                else None
            ),
            "direction": config["objective"]["study_direction"],
            "metric": config["objective"]["primary_metric"],
            "aggregation": config["objective"]["aggregation"],
            "metrics": config["objective"]["metrics"],
            "n_trials": len(study.trials),
            "trial_counts": count_study_trial_states(study),
            "target_complete_trials": config["search"].get("target_complete_trials"),
        }
        (study_dir / "study_summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=True),
            encoding="utf-8",
        )


def save_trial_status(*, trial_dir: Path, payload: dict[str, Any]) -> None:
    """Persist per-trial status metadata for easier debugging and resume analysis."""
    trial_dir.mkdir(parents=True, exist_ok=True)
    (trial_dir / "trial_status.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=True, sort_keys=True),
        encoding="utf-8",
    )


def sample_setup_choice(
    trial: TrialLike,
    setup_choices: list[dict[str, Any]],
) -> tuple[str | None, list[str]]:
    """Sample one linked override bundle when setup choices are configured."""
    if not setup_choices:
        return None, []
    selected_name = trial.suggest_categorical(
        "setup_choice",
        [choice["name"] for choice in setup_choices],
    )
    for choice in setup_choices:
        if choice["name"] == selected_name:
            return selected_name, list(choice["overrides"])
    raise ValueError(f"Unknown setup choice selected: {selected_name}")


def collect_additional_metrics(
    *,
    metrics_file: Path,
    metric_names: list[str],
) -> dict[str, float]:
    """Collect latest values for auxiliary metrics, skipping missing ones."""
    if not metric_names:
        return {}
    collected: dict[str, float] = {}
    for metric_name in metric_names:
        try:
            collected[metric_name] = extract_metric_from_csv(
                metrics_file=metrics_file, metric_name=metric_name, value_mode="last"
            )
        except ValueError:
            continue
    return collected
