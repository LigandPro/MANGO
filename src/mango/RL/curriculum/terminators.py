"""Termination policies for curriculum stage transitions."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass


@dataclass(frozen=True)
class TerminationDecision:
    """Termination output for one update call."""

    should_transition: bool
    reason: str | None


class BaseTerminator:
    """Base terminator interface."""

    def update(self, score: float, stage_step: int) -> TerminationDecision:
        """Update internal state and return transition decision."""
        raise NotImplementedError


class FixedStepsTerminator(BaseTerminator):
    """Transition after a fixed number of stage steps."""

    def __init__(self, max_steps: int) -> None:
        self.max_steps = max_steps

    def update(self, score: float, stage_step: int) -> TerminationDecision:
        del score
        if stage_step >= self.max_steps:
            return TerminationDecision(should_transition=True, reason="max_steps")
        return TerminationDecision(should_transition=False, reason=None)


class SimpleScoreTerminator(BaseTerminator):
    """Transition when score target is reached after min steps."""

    def __init__(
        self, min_steps: int, max_steps: int, target_mean_score: float
    ) -> None:
        self.min_steps = min_steps
        self.max_steps = max_steps
        self.target_mean_score = target_mean_score

    def update(self, score: float, stage_step: int) -> TerminationDecision:
        if stage_step >= self.max_steps:
            return TerminationDecision(should_transition=True, reason="max_steps")
        if stage_step >= self.min_steps and score >= self.target_mean_score:
            return TerminationDecision(
                should_transition=True, reason="target_mean_score"
            )
        return TerminationDecision(should_transition=False, reason=None)


class PlateauTerminator(BaseTerminator):
    """Transition when score improvements plateau over a rolling window."""

    def __init__(
        self, min_steps: int, max_steps: int, window: int, min_delta: float
    ) -> None:
        self.min_steps = min_steps
        self.max_steps = max_steps
        self.window = max(2, window)
        self.min_delta = min_delta
        self._history: deque[float] = deque(maxlen=self.window)

    def update(self, score: float, stage_step: int) -> TerminationDecision:
        self._history.append(float(score))
        if stage_step >= self.max_steps:
            return TerminationDecision(should_transition=True, reason="max_steps")
        if stage_step < self.min_steps or len(self._history) < self.window:
            return TerminationDecision(should_transition=False, reason=None)

        midpoint = len(self._history) // 2
        first_half = list(self._history)[:midpoint]
        second_half = list(self._history)[midpoint:]
        if not first_half or not second_half:
            return TerminationDecision(should_transition=False, reason=None)

        improvement = max(second_half) - max(first_half)
        if improvement < self.min_delta:
            return TerminationDecision(should_transition=True, reason="plateau")
        return TerminationDecision(should_transition=False, reason=None)
