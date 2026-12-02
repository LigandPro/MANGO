"""Optuna-powered hyperparameter search for MANGO RL experiments."""

from __future__ import annotations

import argparse
import concurrent.futures
import os
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Any

from mango.hpo.utils import (
    aggregate_objective_metrics,
    build_derived_reward_overrides,
    build_parallel_trial_env,
    build_trial_overrides,
    collect_additional_metrics,
    compute_optimize_n_trials,
    count_study_trial_states,
    extract_objective_metrics_from_csv,
    find_metrics_file,
    format_study_progress,
    get_best_trial_summary,
    get_study_output_dir,
    get_study_storage_path,
    normalize_reward_overrides,
    parse_search_config,
    render_reward_template,
    run_trial_subprocess,
    sample_parameter,
    sample_setup_choice,
    save_study_artifacts,
    save_trial_status,
    split_sampled_parameters,
)


def _import_optuna() -> Any:
    """Import Optuna lazily so the module can still load without it installed."""
    try:
        import optuna
    except ImportError as exc:  # pragma: no cover - exercised in runtime only
        raise RuntimeError(
            "Optuna is required for parameter search. Install project dependencies with "
            "`uv sync` before running this script."
        ) from exc
    return optuna


def _build_sampler(optuna_module: Any, config: dict[str, Any], prior_trials: int = 0) -> Any:
    """Build an Optuna sampler from config."""
    seed = config["search"]["seed"]
    if seed is not None and prior_trials:
        seed = (seed + prior_trials) % (2**32)
    sampler_name = config["search"]["sampler"]["name"]
    if sampler_name == "random":
        return optuna_module.samplers.RandomSampler(seed=seed)
    return optuna_module.samplers.TPESampler(seed=seed)


def _build_pruner(optuna_module: Any, config: dict[str, Any]) -> Any:
    """Build an Optuna pruner from config."""
    pruner_name = config["search"]["pruner"]["name"]
    if pruner_name == "median":
        return optuna_module.pruners.MedianPruner()
    return optuna_module.pruners.NopPruner()


def _build_study_storage_url(*, output_root: Path, study_name: str) -> str:
    """Build a persistent SQLite storage URL for one study."""
    storage_path = get_study_storage_path(
        output_root=output_root, study_name=study_name
    )
    storage_path.parent.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{storage_path.resolve().as_posix()}"


def _prepare_study_directory(*, config: dict[str, Any], output_root: Path) -> None:
    """Apply existing-study policy before creating the Optuna study."""
    policy = config["execution"]["if_exists"]
    study_name = config["search"]["study_name"]
    get_study_output_dir(output_root=output_root, study_name=study_name).mkdir(
        parents=True,
        exist_ok=True,
    )


def _enqueue_initial_trials_if_empty(study: Any, config: dict[str, Any]) -> None:
    """Seed a fresh Optuna study with known useful parameter configurations."""
    enqueue_trials = config["search"].get("enqueue_trials", [])
    if not enqueue_trials or len(study.trials) > 0:
        return
    for params in enqueue_trials:
        study.enqueue_trial(dict(params))


def _handle_missing_metric(
    *,
    optuna_module: Any,
    config: dict[str, Any],
    trial: Any,
    message: str,
) -> None:
    """Either fail the run or prune the current trial when metrics are missing."""
    if config["execution"]["fail_on_missing_metric"]:
        raise ValueError(message)
    trial.set_user_attr("missing_objective_metric", True)
    raise optuna_module.exceptions.TrialPruned(message)


def _aggregate_seed_objectives(values: list[float], aggregation: str) -> float:
    """Aggregate per-seed objective values into one Optuna scalar."""
    if not values:
        raise ValueError("Cannot aggregate an empty list of seed objective values.")
    if aggregation == "mean":
        return float(statistics.fmean(values))
    if aggregation == "median":
        return float(statistics.median(values))
    if aggregation == "min":
        return float(min(values))
    if aggregation == "max":
        return float(max(values))
    raise ValueError(f"Unsupported seed aggregation '{aggregation}'.")


def _parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Run Optuna search over MANGO RL hyperparameters."
    )
    parser.add_argument(
        "--search-config",
        required=True,
        help="Path to the parameter-search YAML config.",
    )
    parser.add_argument(
        "--study-name",
        help="Override search.study_name without modifying the source YAML.",
    )
    parser.add_argument(
        "--n-trials",
        type=int,
        help="Override search.n_trials.",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        help="Override search.timeout in seconds.",
    )
    parser.add_argument(
        "--sampler-seed",
        type=int,
        help="Override search.seed used by the Optuna sampler.",
    )
    parser.add_argument(
        "--seed-aggregation",
        choices=["mean", "median", "min", "max"],
        help="Override objective.seed_aggregation.",
    )
    parser.add_argument(
        "--if-exists",
        choices=["fail", "resume"],
        help="Override execution.if_exists.",
    )
    return parser.parse_args()


def _apply_cli_overrides(
    config: dict[str, Any], args: argparse.Namespace
) -> dict[str, Any]:
    """Apply explicit runtime overrides to a parsed search config."""
    if args.study_name is not None:
        config["search"]["study_name"] = args.study_name
    if args.n_trials is not None:
        if args.n_trials < 1:
            raise ValueError("'--n-trials' must be >= 1.")
        config["search"]["n_trials"] = args.n_trials
    if args.timeout is not None:
        if args.timeout < 1:
            raise ValueError("'--timeout' must be >= 1 second.")
        config["search"]["timeout"] = args.timeout
    if args.sampler_seed is not None:
        config["search"]["seed"] = args.sampler_seed
    if args.seed_aggregation is not None:
        config["objective"]["seed_aggregation"] = args.seed_aggregation
    if args.if_exists is not None:
        config["execution"]["if_exists"] = args.if_exists
    return config


def _maybe_stop_completed_study(study: Any, config: dict[str, Any]) -> None:
    """Stop Optuna when the COMPLETE-trial target has been reached."""
    target_complete = config["search"].get("target_complete_trials")
    if target_complete is None:
        return
    counts = count_study_trial_states(study)
    if counts["complete"] < int(target_complete):
        return
    stop = getattr(study, "stop", None)
    if callable(stop):
        stop()


def run_search(config: dict[str, Any]) -> Any:
    """Run the Optuna study described by the parsed config."""
    if "seeds" not in config["execution"]:
        config["execution"]["seeds"] = [None]
    if "seed_aggregation" not in config["objective"]:
        config["objective"]["seed_aggregation"] = "median"
    optuna = _import_optuna()
    output_root = Path(config["artifacts"]["output_root"])
    output_root.mkdir(parents=True, exist_ok=True)
    _prepare_study_directory(config=config, output_root=output_root)

    study = optuna.create_study(
        study_name=config["search"]["study_name"],
        direction=config["objective"]["study_direction"],
        sampler=_build_sampler(optuna, config),
        pruner=_build_pruner(optuna, config),
        storage=_build_study_storage_url(
            output_root=output_root,
            study_name=config["search"]["study_name"],
        ),
        load_if_exists=config["execution"]["if_exists"] == "resume",
    )
    # A newly constructed seeded sampler starts its random stream from the
    # beginning. On resume this would repeat startup proposals already made
    # by the previous process. Reseeding avoids replay, but does not restore
    # the exact random stream of an uninterrupted study.
    if config["execution"]["if_exists"] == "resume" and study.trials:
        study.sampler = _build_sampler(optuna, config, prior_trials=len(study.trials))
    _enqueue_initial_trials_if_empty(study, config)

    def objective(trial: Any) -> float:
        setup_choice_name, setup_overrides = sample_setup_choice(
            trial,
            config["setup_choices"],
        )
        sampled_params = {
            parameter["name"]: sample_parameter(trial, parameter)
            for parameter in config["parameters"]
        }
        rl_sampled_params, reward_sampled_params = split_sampled_parameters(
            sampled_params=sampled_params,
            parameter_definitions=config["parameters"],
        )
        derived_reward_sampled_params = build_derived_reward_overrides(
            sampled_params=sampled_params,
            derived_reward_parameters=config["experiment"].get(
                "derived_reward_parameters", []
            ),
        )
        reward_sampled_params = {
            **reward_sampled_params,
            **derived_reward_sampled_params,
        }
        seeds = config["execution"]["seeds"]
        multiseed = not (len(seeds) == 1 and seeds[0] is None)
        trial_dir = (
            output_root / config["search"]["study_name"] / f"trial_{trial.number:04d}"
        )
        if reward_sampled_params:
            reward_template = config["experiment"]["reward_template"]
            if reward_template is None:
                raise RuntimeError(
                    "Reward sampled params require experiment.reward_template."
                )
            reward_sampled_params = normalize_reward_overrides(
                reward_template_config=config["experiment"]["reward_template_config"],
                overrides=reward_sampled_params,
                normalization_groups=config["experiment"][
                    "reward_normalization_groups"
                ],
            )
            rendered_reward_path = render_reward_template(
                template_path=reward_template,
                overrides=reward_sampled_params,
                output_path=trial_dir / "rendered_reward.yaml",
            )
        else:
            rendered_reward_path = None
        base_status_payload = {
            "trial_number": trial.number,
            "sampled_params": sampled_params,
            "setup_choice": setup_choice_name,
            "seeds": seeds,
            "seed_aggregation": config["objective"]["seed_aggregation"],
        }
        save_trial_status(
            trial_dir=trial_dir,
            payload={
                "status": "running",
                **base_status_payload,
            },
        )

        seed_results: list[dict[str, Any]] = []
        objective_values: list[float] = []
        metric_values_by_name: dict[str, list[float]] = {
            metric_spec["name"]: [] for metric_spec in config["objective"]["metrics"]
        }
        report_values_by_name: dict[str, list[float]] = {
            metric_name: [] for metric_name in config["objective"]["report_metrics"]
        }

        seed_runs: list[dict[str, Any]] = []
        for seed in seeds:
            run_name = f"seed_{seed}" if multiseed else None
            overrides, _output_dir, log_dir, _experiment_name = build_trial_overrides(
                base_overrides=config["experiment"]["base_overrides"],
                sampled_params=rl_sampled_params,
                setup_overrides=setup_overrides,
                trial_number=trial.number,
                study_name=config["search"]["study_name"],
                output_root=output_root,
                run_name=run_name,
            )
            if rendered_reward_path is not None:
                overrides.append(f"reward.reward_config={rendered_reward_path}")
            if seed is not None:
                overrides.append(f"seed={seed}")

            # Save the complete, executable configuration for each seed.
            from omegaconf import OmegaConf
            resolved = OmegaConf.merge(
                OmegaConf.create(config["merged_base_config"]),
                OmegaConf.from_dotlist(overrides),
            )
            log_dir.parent.mkdir(parents=True, exist_ok=True)
            OmegaConf.save(resolved, log_dir.parent / "resolved_config.yaml", resolve=True)

            run_log_path = log_dir / "run.log"
            seed_trial_dir = log_dir.parent
            seed_status_payload = {
                **base_status_payload,
                "seed": seed,
                "overrides": overrides,
                "run_log_path": str(run_log_path),
            }
            save_trial_status(
                trial_dir=seed_trial_dir,
                payload={
                    "status": "running",
                    **seed_status_payload,
                },
            )
            seed_runs.append(
                {
                    "seed": seed,
                    "overrides": overrides,
                    "log_dir": log_dir,
                    "run_log_path": run_log_path,
                    "seed_trial_dir": seed_trial_dir,
                    "seed_status_payload": seed_status_payload,
                }
            )

        def run_seed_subprocess(seed_run: dict[str, Any]) -> None:
            run_trial_subprocess(
                base_config_path=config["experiment"]["base_config"],
                python_module=config["execution"]["python_module"],
                overrides=seed_run["overrides"],
                env=build_parallel_trial_env(
                    trial_number=trial.number,
                    parallel_trials=config["execution"]["parallel_trials"],
                    configured_gpu_ids=config["execution"].get("gpu_ids", []),
                    visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
                ),
                run_log_path=seed_run["run_log_path"],
            )

        failures: dict[int | None, subprocess.CalledProcessError] = {}
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=config["execution"].get("parallel_seeds", 1)
        ) as executor:
            future_to_run = {
                executor.submit(run_seed_subprocess, seed_run): seed_run
                for seed_run in seed_runs
            }
            for future, seed_run in future_to_run.items():
                try:
                    future.result()
                except subprocess.CalledProcessError as exc:
                    failures[seed_run["seed"]] = exc

        for seed_run in seed_runs:
            seed = seed_run["seed"]
            log_dir = seed_run["log_dir"]
            run_log_path = seed_run["run_log_path"]
            seed_trial_dir = seed_run["seed_trial_dir"]
            seed_status_payload = seed_run["seed_status_payload"]
            if seed in failures:
                exc = failures[seed]
                save_trial_status(
                    trial_dir=seed_trial_dir,
                    payload={
                        "status": "failed",
                        **seed_status_payload,
                        "error": "subprocess_failed",
                    },
                )
                save_trial_status(
                    trial_dir=trial_dir,
                    payload={
                        "status": "failed",
                        **base_status_payload,
                        "failed_seed": seed,
                        "error": "subprocess_failed",
                    },
                )
                raise RuntimeError(
                    f"Trial {trial.number} seed {seed} failed while running RL training. "
                    f"See log: {run_log_path}"
                ) from exc

            metrics_file = find_metrics_file(log_dir)
            if metrics_file is None:
                save_trial_status(
                    trial_dir=seed_trial_dir,
                    payload={
                        "status": (
                            "failed"
                            if config["execution"]["fail_on_missing_metric"]
                            else "pruned"
                        ),
                        **seed_status_payload,
                        "error": "missing_metrics_file",
                    },
                )
                _handle_missing_metric(
                    optuna_module=optuna,
                    config=config,
                    trial=trial,
                    message=f"No CSV metric files found under {log_dir}.",
                )

            try:
                objective_metric_values = extract_objective_metrics_from_csv(
                    metrics_file=metrics_file,
                    metric_specs=config["objective"]["metrics"],
                )
            except ValueError as exc:
                save_trial_status(
                    trial_dir=seed_trial_dir,
                    payload={
                        "status": (
                            "failed"
                            if config["execution"]["fail_on_missing_metric"]
                            else "pruned"
                        ),
                        **seed_status_payload,
                        "metrics_file": str(metrics_file),
                        "error": str(exc),
                    },
                )
                _handle_missing_metric(
                    optuna_module=optuna,
                    config=config,
                    trial=trial,
                    message=str(exc),
                )

            objective_value = aggregate_objective_metrics(
                metric_values=objective_metric_values,
                metric_specs=config["objective"]["metrics"],
                aggregation=config["objective"]["aggregation"],
            )
            report_metric_values = collect_additional_metrics(
                metrics_file=metrics_file,
                metric_names=config["objective"]["report_metrics"],
            )
            for metric_name, metric_value in objective_metric_values.items():
                metric_values_by_name[metric_name].append(metric_value)
                trial.set_user_attr(f"seed_{seed}/{metric_name}", metric_value)
            for metric_name, metric_value in report_metric_values.items():
                report_values_by_name.setdefault(metric_name, []).append(metric_value)
                trial.set_user_attr(f"seed_{seed}/{metric_name}", metric_value)

            objective_values.append(objective_value)
            seed_result = {
                "seed": seed,
                "metrics_file": str(metrics_file),
                "log_dir": str(log_dir),
                "objective_metric_values": objective_metric_values,
                "report_metric_values": report_metric_values,
                "objective_value": objective_value,
            }
            seed_results.append(seed_result)
            save_trial_status(
                trial_dir=seed_trial_dir,
                payload={
                    "status": "complete",
                    **seed_status_payload,
                    **seed_result,
                },
            )

        objective_value = _aggregate_seed_objectives(
            objective_values,
            config["objective"]["seed_aggregation"],
        )
        for metric_name, values in metric_values_by_name.items():
            if values:
                trial.set_user_attr(
                    metric_name,
                    _aggregate_seed_objectives(
                        values, config["objective"]["seed_aggregation"]
                    ),
                )
                trial.set_user_attr(f"{metric_name}/per_seed", values)
        for metric_name, values in report_values_by_name.items():
            if values:
                trial.set_user_attr(
                    metric_name,
                    _aggregate_seed_objectives(
                        values, config["objective"]["seed_aggregation"]
                    ),
                )
                trial.set_user_attr(f"{metric_name}/per_seed", values)

        if setup_choice_name is not None:
            trial.set_user_attr("setup_choice", setup_choice_name)
        trial.set_user_attr("seed_objective_values", objective_values)
        trial.set_user_attr("seed_aggregation", config["objective"]["seed_aggregation"])
        trial.set_user_attr("seed_results", seed_results)
        if seed_results:
            trial.set_user_attr("metrics_file", seed_results[0]["metrics_file"])
            trial.set_user_attr("log_dir", seed_results[0]["log_dir"])
        save_trial_status(
            trial_dir=trial_dir,
            payload={
                "status": "complete",
                **base_status_payload,
                "seed_results": seed_results,
                "seed_objective_values": objective_values,
                "objective_value": objective_value,
            },
        )
        return objective_value

    def save_after_trial(study_obj: Any, _trial: Any) -> None:
        save_study_artifacts(study=study_obj, config=config, output_root=output_root)
        _maybe_stop_completed_study(study_obj, config)

    remaining_trials = compute_optimize_n_trials(
        config=config,
        study=study,
        if_exists=config["execution"]["if_exists"],
    )
    print(
        format_study_progress(
            config=config, study=study, remaining_attempts=remaining_trials
        )
    )

    if remaining_trials > 0:
        study.optimize(
            objective,
            n_trials=remaining_trials,
            timeout=config["search"]["timeout"],
            n_jobs=config["execution"]["parallel_trials"],
            callbacks=[save_after_trial],
        )
    save_study_artifacts(study=study, config=config, output_root=output_root)
    print(
        format_study_progress(
            config=config,
            study=study,
            remaining_attempts=compute_optimize_n_trials(
                config=config,
                study=study,
                if_exists=config["execution"]["if_exists"],
            ),
        )
    )
    return study


def main() -> None:
    """CLI entrypoint."""
    args = _parse_args()
    config = parse_search_config(args.search_config)
    config = _apply_cli_overrides(config, args)
    study = run_search(config)
    print(f"Study finished: {study.study_name}")
    best_trial_summary = get_best_trial_summary(study)
    if best_trial_summary is None:
        print("Best value: unavailable (no completed trials)")
        print("Best params: unavailable (no completed trials)")
        return
    print(f"Best value: {best_trial_summary['best_value']}")
    print(f"Best params: {best_trial_summary['best_params']}")
    seed = config["execution"]["seeds"][0]
    trial_dir = Path(config["artifacts"]["output_root"]) / study.study_name / f"trial_{study.best_trial.number:04d}"
    if seed is not None:
        trial_dir /= f"seed_{seed}"
    print(f"Winning resolved config (first seed): {trial_dir / 'resolved_config.yaml'}")


if __name__ == "__main__":
    main()
