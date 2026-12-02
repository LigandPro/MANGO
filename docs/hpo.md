# Hyperparameter search

The Optuna runner launches RL subprocesses, reads their CSV metrics and ranks configurations. Run from the repository root with the prior and matching tokenizer at the paths in the base RL configuration. [Quickstart](../examples/hpo/quickstart.yaml) uses [basic RL](../examples/rl/basic.yaml), two short trials and one seed for a short demonstration.

```bash
uv run mango-hpo --search-config examples/hpo/quickstart.yaml --n-trials 1
uv run mango-hpo --search-config examples/hpo/quickstart.yaml --n-trials 2 --if-exists resume
```

`experiment.base_config` provides the RL configuration and `base_overrides` apply to every trial. Parameter definitions set a `target` and a sampling distribution. For example, an `rl` parameter can vary the learning rate, and a `reward` parameter can vary a score weight. Reward parameters require a `reward_template` and a `config_path`. The runner writes a trial-specific rendered reward file. Derived parameters can split the third-stage weight mass among the three reward components. The configurations under [examples/hpo](../examples/hpo) show these forms. Paths in configurations are relative to the working directory.

## Objective and seeds

For each configured seed the runner extracts each objective metric from the CSV log. `value_mode` selects `best`, `last`, `auc`, or `first_step_at_or_above`. AUC is the **unnormalized trapezoidal area over logged step values**, with zero for fewer than two points. Comparisons require compatible step ranges and logging schedules. Threshold mode returns the first logged step meeting the threshold, or the configured fallback (otherwise the last logged step plus one). `direction` controls whether a metric is maximized or minimized.

`objective.aggregation: single` uses one metric. Arithmetic means combine direction-adjusted values. Weighted arithmetic means divide by the sum of weights (`weighted_sum` is an alias for that mean). Geometric means require positive values and compatible maximize directions. The per-seed scalar objectives are then combined using `objective.seed_aggregation` (`mean`, `median`, `min`, or `max`). `objective.report_metrics` records additional values without making them part of the objective. Set `execution.seeds` explicitly when comparing variability across seeds. Use a separate set of seeds to evaluate the selected configuration.

## Budget, persistence and handoff

`search.n_trials` sets the attempt budget when `target_complete_trials` is absent. On resume, previously attempted trials count toward that budget. Alternatively, `target_complete_trials` seeks that many completed trials, subject to `max_trial_attempts`. Failed and pruned attempts consume the attempt budget. `search.timeout` and `--timeout` are in seconds. `--if-exists fail` prevents reusing an existing study. `resume` continues its SQLite study. Resume does not reproduce the exact proposal stream of an uninterrupted run. Running trials are not automatically marked failed. `parallel_trials`, `parallel_seeds` and optional GPU assignment affect resource use; size them for available memory.

Under `artifacts.output_root/<study_name>/`, the runner stores the SQLite study, per-trial status and logs, and—when enabled—`trials.csv`, `best_params.yaml` and `study_summary.json`. Each seed has a `resolved_config.yaml`. Trials that vary the reward also have a rendered reward YAML. The printed winning resolved configuration is for the first seed of the winning trial. `best_params.yaml` contains sampled parameters. Use the resolved RL configuration to rerun a trial. Keep the trial reward file available when using the resolved config. The quickstart disables checkpoint saving during search. Set `WINNING_CONFIG` to the printed path. Use new output and log directories when training the selected agent.

```bash
uv run mango-rl --config "$WINNING_CONFIG" --overrides \
  training.output_dir=outputs/selected-agent \
  training.log_dir=outputs/selected-agent/logs \
  training.save_final_checkpoint=true
```

The four `paper_*.yaml` files specify target-specific reward templates with a shared search protocol. For example, [lenacapavir](../examples/hpo/paper_lenacapavir.yaml) specifies 2,500 RL steps, a 30-completed-trial target capped at 60 attempts, and median unnormalized AUC across seeds 21–23 for `metrics/stage3_scaffold_decoration_meta_raw`. Its target-specific reward template and other settings are part of that configuration. See [RL](rl.md) for reward, curriculum and checkpoint semantics.
