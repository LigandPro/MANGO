"""Adaptive training-temperature scheduler for RL sampling."""

from collections import deque
from dataclasses import dataclass


@dataclass(frozen=True)
class AdaptiveTemperatureSchedulerConfig:
    """Configuration for adaptive temperature scheduling."""

    enabled: bool = False
    monitor: str = "train/mean_score"
    plateau_window: int = 200
    min_delta: float = 0.005
    require_non_decreasing: bool = True
    decline_delta: float = 0.001
    low_reward_threshold: float = 0.45
    scale: float = 1.15
    cooldown_steps: int = 200
    max_temperature: float = 1.8
    max_increases: int = 8
    warmup_steps: int = 200


@dataclass(frozen=True)
class AdaptiveTemperatureUpdate:
    """Return value for a scheduler update."""

    temperature: float
    plateau_detected: bool
    low_reward: bool
    declining: bool
    trend: float
    increase_event: bool
    num_increases: int


class AdaptiveTemperatureScheduler:
    """Increase sampling temperature on low-reward plateaus."""

    def __init__(self, config: AdaptiveTemperatureSchedulerConfig) -> None:
        """Initialize scheduler state."""
        self.config = config
        self._validate_config(config)
        self._history: deque[float] = deque(maxlen=config.plateau_window)
        self._num_increases = 0
        self._last_increase_step: int | None = None

    @classmethod
    def from_config_dict(
        cls, config_dict: dict[str, bool | float | int | str] | None
    ) -> "AdaptiveTemperatureScheduler":
        """Create scheduler from a plain dictionary."""
        if config_dict is None:
            return cls(AdaptiveTemperatureSchedulerConfig())
        return cls(AdaptiveTemperatureSchedulerConfig(**config_dict))

    def update(
        self, current_temperature: float, score_value: float, step: int
    ) -> AdaptiveTemperatureUpdate:
        """Update scheduler state and return a potentially new temperature."""
        self._history.append(float(score_value))
        trend = self._compute_trend()
        declining = self._is_declining(trend)
        plateau_detected = self._is_plateau(trend=trend, declining=declining)
        low_reward = self._is_low_reward()

        increase_event = False
        updated_temperature = float(current_temperature)
        if self._should_increase(
            plateau_detected=plateau_detected, low_reward=low_reward, step=step
        ):
            updated_temperature = min(
                current_temperature * self.config.scale, self.config.max_temperature
            )
            self._num_increases += 1
            self._last_increase_step = step
            increase_event = updated_temperature > current_temperature

        return AdaptiveTemperatureUpdate(
            temperature=updated_temperature,
            plateau_detected=plateau_detected,
            low_reward=low_reward,
            declining=declining,
            trend=trend,
            increase_event=increase_event,
            num_increases=self._num_increases,
        )

    def _compute_trend(self) -> float:
        """Compute mean trend between first and second half of the window."""
        if len(self._history) < self.config.plateau_window:
            return 0.0

        midpoint = self.config.plateau_window // 2
        history_list = list(self._history)
        first_half = history_list[:midpoint]
        second_half = history_list[midpoint:]
        if len(first_half) == 0 or len(second_half) == 0:
            return 0.0

        mean_first = sum(first_half) / len(first_half)
        mean_second = sum(second_half) / len(second_half)
        return mean_second - mean_first

    def _is_declining(self, trend: float) -> bool:
        """Return True when trend indicates a downward trajectory."""
        if len(self._history) < self.config.plateau_window:
            return False
        return trend < -self.config.decline_delta

    def _is_plateau(self, trend: float, declining: bool) -> bool:
        """Return True when improvement in the window is below threshold."""
        if len(self._history) < self.config.plateau_window:
            return False

        midpoint = self.config.plateau_window // 2
        first_half = list(self._history)[:midpoint]
        second_half = list(self._history)[midpoint:]
        if len(first_half) == 0 or len(second_half) == 0:
            return False

        best_first = max(first_half)
        best_second = max(second_half)
        improvement = best_second - best_first
        if self.config.require_non_decreasing and declining:
            return False
        return improvement < self.config.min_delta

    def _is_low_reward(self) -> bool:
        """Return True when window best is below target threshold."""
        if len(self._history) < self.config.plateau_window:
            return False
        return max(self._history) < self.config.low_reward_threshold

    def _should_increase(
        self, plateau_detected: bool, low_reward: bool, step: int
    ) -> bool:
        """Decide whether temperature should be increased this step."""
        if not self.config.enabled:
            return False
        if self._num_increases >= self.config.max_increases:
            return False
        if step < self.config.warmup_steps:
            return False
        if not (plateau_detected and low_reward):
            return False
        if self._last_increase_step is None:
            return True
        return (step - self._last_increase_step) >= self.config.cooldown_steps

    def _validate_config(self, config: AdaptiveTemperatureSchedulerConfig) -> None:
        """Validate scheduler configuration values."""
        if config.plateau_window < 2:
            raise ValueError("adaptive_temperature.plateau_window must be >= 2")
        if config.decline_delta < 0.0:
            raise ValueError("adaptive_temperature.decline_delta must be >= 0")
        if config.scale <= 1.0:
            raise ValueError("adaptive_temperature.scale must be > 1.0")
        if config.max_temperature <= 0.0:
            raise ValueError("adaptive_temperature.max_temperature must be > 0")
        if config.cooldown_steps < 0:
            raise ValueError("adaptive_temperature.cooldown_steps must be >= 0")
        if config.max_increases < 0:
            raise ValueError("adaptive_temperature.max_increases must be >= 0")
        if config.warmup_steps < 0:
            raise ValueError("adaptive_temperature.warmup_steps must be >= 0")
