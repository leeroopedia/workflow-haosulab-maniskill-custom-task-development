"""Tests for reward utility functions."""

import torch

from src.rewards.reward_utils import (
    reaching_reward,
    placement_reward,
    staged_reward,
)


def test_reaching_reward_at_target():
    """Reward should be 1.0 when current position equals target."""
    pos = torch.tensor([[0.0, 0.0, 0.0]])
    target = torch.tensor([[0.0, 0.0, 0.0]])
    reward = reaching_reward(pos, target)
    assert torch.allclose(reward, torch.tensor([1.0]))


def test_reaching_reward_decreases_with_distance():
    """Reward should decrease as distance increases."""
    target = torch.zeros(1, 3)
    close = torch.tensor([[0.01, 0.0, 0.0]])
    far = torch.tensor([[1.0, 0.0, 0.0]])
    r_close = reaching_reward(close, target)
    r_far = reaching_reward(far, target)
    assert r_close > r_far


def test_reaching_reward_batched():
    """Should work with batched inputs."""
    pos = torch.rand(32, 3)
    target = torch.rand(32, 3)
    reward = reaching_reward(pos, target)
    assert reward.shape == (32,)
    assert (reward >= 0).all()
    assert (reward <= 1).all()


def test_placement_reward_xy_only():
    """XY-only mode should ignore Z differences."""
    obj = torch.tensor([[0.0, 0.0, 0.5]])
    goal = torch.tensor([[0.0, 0.0, 0.0]])
    r_xy = placement_reward(obj, goal, xy_only=True)
    r_3d = placement_reward(obj, goal, xy_only=False)
    # XY distance is 0, so xy reward should be ~1.0
    assert torch.allclose(r_xy, torch.tensor([1.0]))
    # 3D distance is 0.5, so 3d reward should be less
    assert r_3d < r_xy


def test_staged_reward_gating():
    """Placement reward should be gated by reaching distance."""
    reaching = torch.tensor([0.8, 0.8])
    placement = torch.tensor([0.5, 0.5])
    dist = torch.tensor([0.005, 0.1])  # first reached, second not

    reward = staged_reward(
        reaching,
        placement,
        reached_threshold=0.01,
        reaching_distance=dist,
    )
    # First env: 0.8 + 0.5 = 1.3
    # Second env: 0.8 + 0 = 0.8
    assert torch.allclose(reward[0], torch.tensor(1.3))
    assert torch.allclose(reward[1], torch.tensor(0.8))


def test_staged_reward_success_bonus():
    """Success bonus should override reward for successful envs."""
    reaching = torch.tensor([0.5, 0.5])
    placement = torch.tensor([0.5, 0.5])
    success = torch.tensor([True, False])

    reward = staged_reward(
        reaching,
        placement,
        success_bonus=10.0,
        success_mask=success,
    )
    assert reward[0] == 10.0
    assert reward[1] < 10.0
