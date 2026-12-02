# Goal-directed RL

Run commands from the repository root. Start with a pretrained model checkpoint and the matching tokenizer. The examples read `artifacts/prior.ckpt` and `artifacts/tokenizer`. Change `model.prior_ckpt`, `model.agent_ckpt` and `tokenizer.tokenizer_path` together when using other artifacts. The prior supplies the fixed reference likelihood. The agent starts from `agent_ckpt`, normally the same checkpoint. An exported agent checkpoint can initialize another RL run or be sampled with the same tokenizer.

```bash
uv run mango-rl --config examples/rl/basic.yaml
uv run mango-rl --config examples/rl/curriculum.yaml
uv run mango-rl --config examples/rl/scaffold.yaml --overrides training.accelerator=gpu training.precision=32-true
uv run mango-sample --checkpoint outputs/rl-smoke/final_agent.ckpt --tokenizer artifacts/tokenizer --num-mols 100 --output outputs/agent.smi
```

[Basic](../examples/rl/basic.yaml) is a two-step CPU example for checking the training workflow. [Scaffold](../examples/rl/scaffold.yaml) is a longer example. Adjust hardware, steps and target for the intended task. `rl.max_length` includes the start token and must fit the model context. Overrides use OmegaConf dot notation. Run `uv run mango-rl --help` for CLI options.

The trainer samples from the agent and scores the decoded molecules. For a draw with score *s*, the target log likelihood is the frozen prior’s log likelihood plus `rl.sigma` × *s*. The REINVENT loss is the squared difference between the agent’s log likelihood and that target. `rl.kl_coef` and `rl.entropy_coef` set additional regularization terms. `rl.training_temperature`, `rl.batch_size`, `rl.learning_rate`, `rl.optimizer`, and `rl.n_steps` control sampling and updates. Optional adaptive-temperature settings are under `rl.adaptive_temperature`. The prior stays frozen. Agent exports contain weights and model hyperparameters for sampling or initialization. Exact training continuation would also require the optimizer, replay, and curriculum state.

`reward.reward_config` names a separate YAML file, resolved relative to the working directory. Each metric specifies a registered name, weight, mode, optional modifier and metric `kwargs`; `invalid_penalty` and arithmetic or geometric aggregation control the combined reward. See [similarity](../examples/rl/reward_similarity.yaml) and [scaffold reward](../examples/rl/reward_scaffold.yaml). The latter uses `staged_adaptive_similarity`: smooth scaffold-similarity gates blend whole-molecule similarity, scaffold similarity and substituent dissimilarity. Its toluene target is illustrative. The reward encourages the configured properties; it does not guarantee retention of a particular scaffold or experimental activity.

`diversity` can enable experience replay, scaffold memory and SMILES repetition memory. Replay retains and resamples scored molecules according to its capacity, threshold, frequency and sampling settings. Scaffold memory penalizes frequent scaffolds. The scaffold example disables it, avoiding a direct penalty on repeated target scaffolds, and enables replay. Repetition memory applies a penalty based on prior occurrences of a SMILES. These mechanisms change the training objective and should be reported with their parameters.

[Curriculum](../examples/rl/curriculum.yaml) enables ordered stage-specific reward files. A stage can override sigma and temperature and use `fixed_steps`, `simple` score threshold, or `plateau` termination. `rl.n_steps` remains the overall training duration. The last stage does not itself stop training. `curriculum.memory_policy` controls retention or purging on transitions, and `on_transition` can reset replay or adaptive temperature. The two-stage example is a four-step execution check. It is separate from the smooth gates inside `staged_adaptive_similarity`.

The configured output directory receives the resolved `config.yaml`, `final_agent.ckpt`, and `checkpoints/best.ckpt` when checkpoint saving is enabled. Best is ranked by logged `train/mean_score`. Scores can change meaning across curriculum stages. CSV metrics are under `training.log_dir/training.experiment_name/version_*/metrics.csv`. Use distinct output and log directories for independent runs. See [HPO](hpo.md) for selecting configurations from multiple runs.
