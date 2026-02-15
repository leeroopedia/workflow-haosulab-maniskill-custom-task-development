"""
Reward shaping primitives for ManiSkill custom tasks.

Provides vectorized reward functions that operate on batched tensors
for GPU-parallel environments. These building blocks can be composed
to create multi-stage dense reward functions.
"""

import torch


def reaching_reward(
    current_pos: torch.Tensor,
    target_pos: torch.Tensor,
    temperature: float = 5.0,
) -> torch.Tensor:
    """Compute a reaching reward based on distance to a target.

    Uses tanh-based shaping: ``1 - tanh(temperature * distance)``.
    Produces values in (0, 1] where 1 means at the target.

    Args:
        current_pos: Current position tensor, shape ``(B, D)``.
        target_pos: Target position tensor, shape ``(B, D)``.
        temperature: Controls how quickly reward falls off with distance.
            Higher values make the reward sharper near the target.

    Returns:
        Reward tensor of shape ``(B,)`` in range (0, 1].
    """
    dist = torch.linalg.norm(current_pos - target_pos, dim=-1)
    return 1.0 - torch.tanh(temperature * dist)


def placement_reward(
    object_pos: torch.Tensor,
    goal_pos: torch.Tensor,
    temperature: float = 5.0,
    xy_only: bool = True,
) -> torch.Tensor:
    """Compute a placement reward for moving an object to a goal.

    Args:
        object_pos: Object position, shape ``(B, 3)``.
        goal_pos: Goal position, shape ``(B, 3)``.
        temperature: Reward sharpness.
        xy_only: If True, only compare x-y coordinates.

    Returns:
        Reward tensor of shape ``(B,)`` in range (0, 1].
    """
    if xy_only:
        dist = torch.linalg.norm(
            object_pos[..., :2] - goal_pos[..., :2], dim=-1
        )
    else:
        dist = torch.linalg.norm(object_pos - goal_pos, dim=-1)
    return 1.0 - torch.tanh(temperature * dist)


def staged_reward(
    reaching: torch.Tensor,
    placement: torch.Tensor,
    reached_threshold: float = 0.01,
    reaching_distance: torch.Tensor = None,
    success_bonus: float = 4.0,
    success_mask: torch.Tensor = None,
) -> torch.Tensor:
    """Combine reaching and placement into a staged dense reward.

    The placement reward is only added once the robot has reached the
    pre-manipulation pose (distance < threshold). A bonus is given on
    success.

    Args:
        reaching: Reaching reward, shape ``(B,)``.
        placement: Placement reward, shape ``(B,)``.
        reached_threshold: Distance threshold to enable placement reward.
        reaching_distance: Actual distance values for gating, shape ``(B,)``.
            Required if reached_threshold is used.
        success_bonus: Flat bonus for successful environments.
        success_mask: Boolean tensor of shape ``(B,)`` indicating success.

    Returns:
        Combined reward tensor of shape ``(B,)``.
    """
    reward = reaching.clone()

    if reaching_distance is not None:
        reached = reaching_distance < reached_threshold
        reward = reward + placement * reached
    else:
        reward = reward + placement

    if success_mask is not None:
        reward[success_mask] = success_bonus

    return reward
