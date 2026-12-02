"""Runtime reward routing and transition hooks for curriculum learning."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from mango.RL.config import CurriculumConfig, CurriculumStageConfig
from mango.RL.curriculum.engine import CurriculumEngine, StageUpdate

RewardFn = Callable[[list[str | None], bool], Any]


@dataclass
class CurriculumRuntime:
    """Stage-aware reward runtime with optional transition hooks."""

    enabled: bool
    engine: CurriculumEngine | None
    _base_reward_fn: RewardFn | None
    _stage_reward_functions: list[RewardFn]
    _stages: list[CurriculumStageConfig]
    _memory_policy: str
    _reset_adaptive_temperature_on_transition: bool
    _reset_replay_on_transition: bool
    _transition_hooks: dict[str, Callable[[], None]]

    @classmethod
    def disabled(cls, base_reward_fn: RewardFn) -> CurriculumRuntime:
        """Create disabled runtime that always uses base reward.

        Args:
            base_reward_fn: Fallback reward callable.

        Returns:
            Disabled runtime.
        """
        return cls(
            enabled=False,
            engine=None,
            _base_reward_fn=base_reward_fn,
            _stage_reward_functions=[],
            _stages=[],
            _memory_policy="retain",
            _reset_adaptive_temperature_on_transition=False,
            _reset_replay_on_transition=False,
            _transition_hooks={},
        )

    @classmethod
    def from_stage_reward_functions(
        cls,
        curriculum: CurriculumConfig,
        stage_reward_functions: list[RewardFn],
        base_reward_fn: RewardFn | None = None,
    ) -> CurriculumRuntime:
        """Create runtime from curriculum config and stage reward functions.

        Args:
            curriculum: Curriculum configuration.
            stage_reward_functions: One reward callable per stage.
            base_reward_fn: Optional baseline fallback reward.

        Returns:
            Initialized runtime.
        """
        if not curriculum.enabled:
            if base_reward_fn is None:
                raise ValueError(
                    "base_reward_fn is required when curriculum is disabled."
                )
            return cls.disabled(base_reward_fn=base_reward_fn)

        if len(stage_reward_functions) != len(curriculum.stages):
            raise ValueError(
                "stage_reward_functions length must match curriculum.stages length."
            )

        return cls(
            enabled=True,
            engine=CurriculumEngine(stages=curriculum.stages),
            _base_reward_fn=base_reward_fn,
            _stage_reward_functions=stage_reward_functions,
            _stages=curriculum.stages,
            _memory_policy=curriculum.memory_policy,
            _reset_adaptive_temperature_on_transition=(
                curriculum.on_transition.reset_adaptive_temperature
            ),
            _reset_replay_on_transition=curriculum.on_transition.reset_replay,
            _transition_hooks={},
        )

    def register_transition_hook(self, name: str, hook: Callable[[], None]) -> None:
        """Register a hook called on stage transition for a policy name.

        Args:
            name: Policy name, e.g. ``purge_all``.
            hook: Callback with no arguments.
        """
        self._transition_hooks[name] = hook

    def compute_rewards(
        self,
        smiles_list: list[str | None],
        return_detailed: bool = False,
        for_replay: bool = False,
    ) -> Any:
        """Compute rewards from active stage or baseline function.

        Args:
            smiles_list: Input molecules.
            return_detailed: Whether detailed metric outputs are requested.
            for_replay: Flag for replay-path calls. Included for API clarity.

        Returns:
            Reward values (and optional details) from selected function.
        """
        del for_replay
        reward_fn = self._resolve_reward_fn()
        return reward_fn(smiles_list, return_detailed=return_detailed)

    def update(self, mean_score: float, global_step: int) -> StageUpdate:
        """Advance runtime and execute transition hooks when needed.

        Args:
            mean_score: Current batch mean score.
            global_step: Global training step.

        Returns:
            Stage update information.
        """
        if not self.enabled or self.engine is None:
            return StageUpdate(
                transitioned=False,
                reason="disabled",
                stage_index=0,
                previous_stage_index=0,
                stage_step=0,
            )

        update = self.engine.update(step_score=mean_score, global_step=global_step)
        if update.transitioned:
            hook = self._transition_hooks.get(self._memory_policy)
            if hook is not None:
                hook()
        return update

    def _resolve_reward_fn(self) -> RewardFn:
        """Return reward function for current runtime stage."""
        if not self.enabled:
            if self._base_reward_fn is None:
                raise ValueError("Disabled runtime requires base reward function.")
            return self._base_reward_fn
        if self.engine is None:
            raise ValueError("Enabled runtime requires curriculum engine.")
        return self._stage_reward_functions[self.engine.active_stage_index]

    def active_stage(self) -> CurriculumStageConfig | None:
        """Return active stage config when curriculum is enabled."""
        if not self.enabled or self.engine is None:
            return None
        return self._stages[self.engine.active_stage_index]

    def state_dict(self) -> dict[str, dict[str, int]]:
        """Serialize runtime state for checkpointing."""
        if not self.enabled or self.engine is None:
            return {"enabled": 0, "engine": {}}
        return {"enabled": 1, "engine": self.engine.state_dict()}

    def load_state_dict(self, state: dict[str, dict[str, int]]) -> None:
        """Restore runtime state from checkpoint payload."""
        if not self.enabled or self.engine is None:
            return
        engine_state = state.get("engine", {})
        if engine_state:
            self.engine.load_state_dict(engine_state)

    def should_reset_adaptive_temperature_on_transition(self) -> bool:
        """Return whether adaptive temperature should be reset on transition."""
        return self._reset_adaptive_temperature_on_transition

    def should_reset_replay_on_transition(self) -> bool:
        """Return whether replay memory should be reset on transition."""
        return self._reset_replay_on_transition
