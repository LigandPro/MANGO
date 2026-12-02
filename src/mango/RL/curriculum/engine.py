"""State machine for curriculum stage progression."""

from __future__ import annotations

from dataclasses import dataclass

from mango.RL.config import CurriculumStageConfig
from mango.RL.curriculum.terminators import (
    BaseTerminator,
    FixedStepsTerminator,
    PlateauTerminator,
    SimpleScoreTerminator,
)


@dataclass(frozen=True)
class StageUpdate:
    """Result of a curriculum engine update."""

    transitioned: bool
    reason: str
    stage_index: int
    previous_stage_index: int
    stage_step: int


class CurriculumEngine:
    """Manage stage transitions based on termination policies."""

    def __init__(self, stages: list[CurriculumStageConfig]) -> None:
        """Create engine with ordered stages.

        Args:
            stages: Ordered curriculum stage definitions.
        """
        if not stages:
            raise ValueError("CurriculumEngine requires at least one stage.")
        self.stages = stages
        self.active_stage_index = 0
        self.stage_step = 0
        self.num_transitions = 0
        self._terminator = self._build_terminator(self.current_stage())

    def current_stage(self) -> CurriculumStageConfig:
        """Return currently active stage configuration."""
        return self.stages[self.active_stage_index]

    def update(self, step_score: float, global_step: int) -> StageUpdate:
        """Advance stage state by one step and evaluate transition.

        Args:
            step_score: Mean score for this step.
            global_step: Global optimizer step; tracked for API compatibility.

        Returns:
            Stage update decision.
        """
        del global_step
        self.stage_step += 1
        previous_stage = self.active_stage_index
        decision = self._terminator.update(score=step_score, stage_step=self.stage_step)

        if (
            decision.should_transition
            and self.active_stage_index < len(self.stages) - 1
        ):
            self.active_stage_index += 1
            self.num_transitions += 1
            self.stage_step = 0
            self._terminator = self._build_terminator(self.current_stage())
            return StageUpdate(
                transitioned=True,
                reason=decision.reason or "transition",
                stage_index=self.active_stage_index,
                previous_stage_index=previous_stage,
                stage_step=self.stage_step,
            )

        return StageUpdate(
            transitioned=False,
            reason=decision.reason or "none",
            stage_index=self.active_stage_index,
            previous_stage_index=previous_stage,
            stage_step=self.stage_step,
        )

    def state_dict(self) -> dict[str, int]:
        """Return serializable state for checkpointing."""
        return {
            "active_stage_index": self.active_stage_index,
            "stage_step": self.stage_step,
            "num_transitions": self.num_transitions,
        }

    def load_state_dict(self, state: dict[str, int]) -> None:
        """Restore engine state from checkpoint payload.

        Args:
            state: State dict produced by ``state_dict``.
        """
        self.active_stage_index = int(state.get("active_stage_index", 0))
        self.stage_step = int(state.get("stage_step", 0))
        self.num_transitions = int(state.get("num_transitions", 0))
        self._terminator = self._build_terminator(self.current_stage())

    def _build_terminator(self, stage: CurriculumStageConfig) -> BaseTerminator:
        """Instantiate terminator for a stage definition."""
        termination = stage.termination
        term_type = termination.type.lower()
        if term_type == "fixed_steps":
            return FixedStepsTerminator(max_steps=termination.max_steps)
        if term_type == "simple":
            if termination.target_mean_score is None:
                raise ValueError(
                    "simple termination requires target_mean_score in stage config."
                )
            return SimpleScoreTerminator(
                min_steps=termination.min_steps,
                max_steps=termination.max_steps,
                target_mean_score=termination.target_mean_score,
            )
        if term_type == "plateau":
            return PlateauTerminator(
                min_steps=termination.min_steps,
                max_steps=termination.max_steps,
                window=termination.window,
                min_delta=termination.min_delta,
            )
        raise ValueError(f"Unsupported termination type: {termination.type}")
