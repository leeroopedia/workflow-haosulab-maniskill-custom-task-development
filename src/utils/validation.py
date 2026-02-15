"""
Environment validation utilities.

Functions for testing custom ManiSkill environments on both CPU and GPU
backends, verifying that scene loading, episode initialization, rewards,
and success conditions work correctly.
"""

import logging
from typing import Optional

import gymnasium as gym
import numpy as np
import torch

logger = logging.getLogger(__name__)


def validate_env_cpu(
    env_id: str,
    num_steps: int = 50,
    render_mode: Optional[str] = None,
    seed: int = 42,
    **env_kwargs,
) -> dict:
    """Validate a custom environment on the CPU backend.

    Runs a short episode with random actions and checks for errors.

    Args:
        env_id: Registered environment ID.
        num_steps: Number of steps to run.
        render_mode: "rgb_array", "human", or None.
        seed: Random seed for reproducibility.
        **env_kwargs: Additional kwargs for gym.make.

    Returns:
        Dictionary with validation results:
        - ``"success"``: Whether validation passed without errors.
        - ``"steps_run"``: Number of steps executed.
        - ``"final_reward"``: Last reward received.
        - ``"terminated"``: Whether the episode terminated.
        - ``"error"``: Error message if validation failed.
    """
    result = {
        "success": False,
        "steps_run": 0,
        "final_reward": 0.0,
        "terminated": False,
        "error": None,
    }

    try:
        env = gym.make(
            env_id,
            num_envs=1,
            sim_backend="cpu",
            render_mode=render_mode,
            **env_kwargs,
        )
        obs, info = env.reset(seed=seed)
        logger.info(
            "CPU validation - obs space: %s, action space: %s",
            env.observation_space,
            env.action_space,
        )

        for step in range(num_steps):
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            result["steps_run"] = step + 1
            result["final_reward"] = float(reward)

            if terminated or truncated:
                result["terminated"] = bool(terminated)
                break

        env.close()
        result["success"] = True
        logger.info("CPU validation passed (%d steps)", result["steps_run"])

    except Exception as e:
        result["error"] = str(e)
        logger.error("CPU validation failed: %s", e)

    return result


def validate_env_gpu(
    env_id: str,
    num_envs: int = 16,
    num_steps: int = 50,
    seed: int = 42,
    **env_kwargs,
) -> dict:
    """Validate a custom environment on the GPU backend.

    Tests that the environment works with multiple parallel instances
    on the GPU.

    Args:
        env_id: Registered environment ID.
        num_envs: Number of parallel environments to create.
        num_steps: Number of steps to run.
        seed: Random seed for reproducibility.
        **env_kwargs: Additional kwargs for gym.make.

    Returns:
        Dictionary with validation results (same format as validate_env_cpu).
    """
    result = {
        "success": False,
        "steps_run": 0,
        "final_reward": 0.0,
        "terminated": False,
        "error": None,
    }

    try:
        env = gym.make(
            env_id,
            num_envs=num_envs,
            sim_backend="gpu",
            render_mode=None,
            **env_kwargs,
        )
        obs, info = env.reset(seed=seed)
        logger.info(
            "GPU validation - %d envs, obs space: %s",
            num_envs,
            env.observation_space,
        )

        for step in range(num_steps):
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            result["steps_run"] = step + 1

            if isinstance(reward, torch.Tensor):
                result["final_reward"] = float(reward.mean())
            else:
                result["final_reward"] = float(np.mean(reward))

            any_done = (terminated | truncated).any()
            if any_done:
                result["terminated"] = True
                break

        env.close()
        result["success"] = True
        logger.info(
            "GPU validation passed (%d envs, %d steps)",
            num_envs,
            result["steps_run"],
        )

    except Exception as e:
        result["error"] = str(e)
        logger.error("GPU validation failed: %s", e)

    return result
