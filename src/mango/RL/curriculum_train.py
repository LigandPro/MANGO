"""Curriculum RL training entrypoint.

This entrypoint is separate from the baseline REINVENT trainer. It currently
reuses shared setup logic and delegates model training to the baseline trainer.
"""

from __future__ import annotations

from mango.RL.config import RewardConfig, RLTrainingConfig
from mango.RL.curriculum.runtime import CurriculumRuntime
from mango.RL.reward_builder import RewardBuilder


def build_curriculum_runtime(
    config: RLTrainingConfig, base_reward_fn
) -> CurriculumRuntime:
    """Build curriculum runtime with one reward function per stage.

    Args:
        config: RL training config with curriculum section.
        base_reward_fn: Fallback single-stage reward function.

    Returns:
        CurriculumRuntime for stage-aware reward routing.
    """
    if not config.curriculum.enabled:
        return CurriculumRuntime.disabled(base_reward_fn=base_reward_fn)

    stage_reward_functions = []
    for stage in config.curriculum.stages:
        if stage.reward_config is None:
            raise ValueError(
                f"Stage '{stage.name}' requires reward_config when curriculum is enabled."
            )
        stage_reward_config = RewardConfig.from_yaml(stage.reward_config)
        stage_reward_fn = RewardBuilder(stage_reward_config).build()
        stage_reward_functions.append(stage_reward_fn)

    return CurriculumRuntime.from_stage_reward_functions(
        curriculum=config.curriculum,
        stage_reward_functions=stage_reward_functions,
        base_reward_fn=base_reward_fn,
    )


def main() -> None:
    """Compatibility entry point; configure stages in the YAML file."""
    from mango.rl_cli import main as run
    run()


if __name__ == "__main__":
    main()
