from typing import Literal

import numpy as np
from torch import Tensor


def min_max_scale(
    scores: np.ndarray | Tensor, mode: Literal["min", "max"]
) -> np.ndarray | Tensor:
    if mode == "max":
        return (scores - scores.min()) / (scores.max() - scores.min())
    return (scores.max() - scores) / (scores.max() - scores.min())


def step_threshold(
    scores: np.ndarray | Tensor,
    mode: Literal["min", "max", "between"],
    threshold: float | tuple[float],
) -> np.ndarray | Tensor:
    if mode == "max":
        return (
            (scores >= threshold).astype(scores.dtype)
            if isinstance(scores, np.ndarray)
            else (scores >= threshold).float()
        )
    if mode == "min":
        return (
            (scores <= threshold).astype(scores.dtype)
            if isinstance(scores, np.ndarray)
            else (scores <= threshold).float()
        )
    # mode == "between"
    # threshold is a tuple with (lower_bound, upper_bound)
    lower, upper = threshold
    return (
        ((scores >= lower) & (scores <= upper)).astype(scores.dtype)
        if isinstance(scores, np.ndarray)
        else ((scores >= lower) & (scores <= upper)).float()
    )


def linear_threshold(
    scores: np.ndarray | Tensor,
    mode: Literal["min", "max", "between"],
    threshold: tuple[float],
) -> np.ndarray | Tensor:
    if mode == "max":
        # threshold = (upper, buffer)
        upper, buffer = threshold
        lower_bound = upper - buffer

        if isinstance(scores, np.ndarray):
            result = np.clip((scores - lower_bound) / buffer, 0.0, 1.0)
        else:
            import torch

            result = torch.clamp((scores - lower_bound) / buffer, 0.0, 1.0)

    elif mode == "min":
        # threshold = (lower, buffer)
        lower, buffer = threshold
        upper_bound = lower + buffer

        if isinstance(scores, np.ndarray):
            result = np.clip((upper_bound - scores) / buffer, 0.0, 1.0)
        else:
            import torch

            result = torch.clamp((upper_bound - scores) / buffer, 0.0, 1.0)

    else:  # mode == "between"
        # threshold = (lower, upper, buffer)
        lower, upper, buffer = threshold

        if isinstance(scores, np.ndarray):
            # Linear increase from lower-buffer to lower
            left_part = np.clip((scores - (lower - buffer)) / buffer, 0.0, 1.0)
            # Constant 1 between lower and upper
            middle_part = ((scores >= lower) & (scores <= upper)).astype(scores.dtype)
            # Linear decrease from upper to upper+buffer
            right_part = np.clip((upper + buffer - scores) / buffer, 0.0, 1.0)

            result = np.where(
                scores < lower,
                left_part,
                np.where(scores <= upper, middle_part, right_part),
            )
        else:
            import torch

            # Linear increase from lower-buffer to lower
            left_part = torch.clamp((scores - (lower - buffer)) / buffer, 0.0, 1.0)
            # Constant 1 between lower and upper
            middle_part = ((scores >= lower) & (scores <= upper)).float()
            # Linear decrease from upper to upper+buffer
            right_part = torch.clamp((upper + buffer - scores) / buffer, 0.0, 1.0)

            result = torch.where(
                scores < lower,
                left_part,
                torch.where(scores <= upper, middle_part, right_part),
            )

    return result


def gaussian_threshold(
    scores: np.ndarray | Tensor,
    mode: Literal["min", "max", "between"],
    threshold: tuple[float],
) -> np.ndarray | Tensor:
    mu, sigma = threshold

    if isinstance(scores, np.ndarray):
        # NumPy implementation
        if mode == "max":
            # Left part: gaussian density, right part (>= mu): constant 1
            result = np.exp(-0.5 * ((scores - mu) / sigma) ** 2)
            result = np.where(scores >= mu, 1.0, result)
        elif mode == "min":
            # Right part: gaussian density, left part (<= mu): constant 1
            result = np.exp(-0.5 * ((scores - mu) / sigma) ** 2)
            result = np.where(scores <= mu, 1.0, result)
        else:  # mode == "between"
            # Standard gaussian bell curve
            result = np.exp(-0.5 * ((scores - mu) / sigma) ** 2)
    else:
        # PyTorch Tensor implementation
        import torch

        if mode == "max":
            # Left part: gaussian density, right part (>= mu): constant 1
            result = torch.exp(-0.5 * ((scores - mu) / sigma) ** 2)
            result = torch.where(scores >= mu, torch.ones_like(result), result)
        elif mode == "min":
            # Right part: gaussian density, left part (<= mu): constant 1
            result = torch.exp(-0.5 * ((scores - mu) / sigma) ** 2)
            result = torch.where(scores <= mu, torch.ones_like(result), result)
        else:  # mode == "between"
            # Standard gaussian bell curve
            result = torch.exp(-0.5 * ((scores - mu) / sigma) ** 2)

    return result


def sigmoid_threshold(
    scores: np.ndarray | Tensor,
    mode: Literal["min", "max"],
    threshold: tuple[float],
) -> np.ndarray | Tensor:
    loc, scale = threshold

    if isinstance(scores, np.ndarray):
        # NumPy implementation
        if mode == "max":
            # Sigmoid: 0 below loc, 1 above loc, steepness controlled by scale
            result = 1 / (1 + np.exp(-scale * (scores - loc)))
        elif mode == "min":
            # Sigmoid: 1 below loc, 0 above loc
            result = 1 / (1 + np.exp(scale * (scores - loc)))
        else:
            raise ValueError(f"Mode should be 'min' or 'max'. Got {mode}")

    else:
        # PyTorch Tensor implementation
        import torch

        if mode == "max":
            # Sigmoid: 0 below loc, 1 above loc, steepness controlled by scale
            result = 1 / (1 + torch.exp(-scale * (scores - loc)))
        elif mode == "min":
            # Sigmoid: 1 below loc, 0 above loc
            result = 1 / (1 + torch.exp(scale * (scores - loc)))
        else:
            raise ValueError(f"Mode should be 'min' or 'max'. Got {mode}")

    return result


def linear_sigmoid_threshold(
    scores: np.ndarray | Tensor,
    mode: Literal["min", "max"],
    threshold: tuple[float],
) -> np.ndarray | Tensor:
    loc, scale = threshold

    if isinstance(scores, np.ndarray):
        # NumPy implementation
        if mode == "max":
            line = lambda x: scale / 4 * (x - loc) + 0.5
            result = 1 / (1 + np.exp(-scale * (scores - loc)))
        elif mode == "min":
            line = lambda x: -scale / 4 * (x - loc) + 0.5
            result = 1 / (1 + np.exp(scale * (scores - loc)))
        else:
            raise ValueError(f"Mode should be 'min' or 'max'. Got {mode}")
        result = np.where(result <= 0.5, line(scores), result)

    else:
        # PyTorch Tensor implementation
        import torch

        if mode == "max":
            line = lambda x: scale / 4 * (x - loc) + 0.5
            result = 1 / (1 + torch.exp(-scale * (scores - loc)))
        elif mode == "min":
            line = lambda x: -scale / 4 * (x - loc) + 0.5
            result = 1 / (1 + torch.exp(scale * (scores - loc)))
        else:
            raise ValueError(f"Mode should be 'min' or 'max'. Got {mode}")
        result = torch.where(result <= 0.5, line(scores), result)

    return result
