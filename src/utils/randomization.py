"""
Randomization utilities for episode initialization.

Provides batched random sampling functions for placing objects, setting
goal positions, and adding noise — all compatible with GPU-parallel
ManiSkill environments.
"""

from typing import Optional, Tuple

import torch

from mani_skill.envs.utils.randomization.samplers import (
    UniformPlacementSampler,
)


def sample_uniform_xy(
    batch_size: int,
    x_range: Tuple[float, float] = (-0.1, 0.1),
    y_range: Tuple[float, float] = (-0.1, 0.1),
    z: float = 0.0,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Sample random XY positions with a fixed Z coordinate.

    Args:
        batch_size: Number of positions to sample (typically ``len(env_idx)``).
        x_range: (min_x, max_x) sampling range.
        y_range: (min_y, max_y) sampling range.
        z: Fixed Z coordinate for all samples.
        device: Torch device for the output tensor.

    Returns:
        Tensor of shape ``(batch_size, 3)`` with randomized XY and fixed Z.
    """
    xyz = torch.zeros((batch_size, 3), device=device)
    xyz[:, 0] = (
        torch.rand(batch_size, device=device) * (x_range[1] - x_range[0])
        + x_range[0]
    )
    xyz[:, 1] = (
        torch.rand(batch_size, device=device) * (y_range[1] - y_range[0])
        + y_range[0]
    )
    xyz[:, 2] = z
    return xyz


def create_uniform_placement_sampler(
    bounds: Tuple[Tuple[float, ...], Tuple[float, ...]],
    batch_size: int,
    device: Optional[torch.device] = None,
) -> UniformPlacementSampler:
    """Create a UniformPlacementSampler for non-overlapping object placement.

    Use this when placing multiple objects that should not overlap.

    Args:
        bounds: ((low_x, low_y, ...), (high_x, high_y, ...)) sampling bounds.
        batch_size: Number of parallel environments.
        device: Torch device.

    Returns:
        Configured UniformPlacementSampler instance.

    Example:
        >>> sampler = create_uniform_placement_sampler(
        ...     bounds=((-0.15, -0.15), (0.15, 0.15)),
        ...     batch_size=len(env_idx),
        ... )
        >>> pos1 = sampler.sample(radius=0.03, max_trials=100)
        >>> pos2 = sampler.sample(radius=0.03, max_trials=100)
    """
    return UniformPlacementSampler(
        bounds=bounds,
        batch_size=batch_size,
        device=device,
    )
