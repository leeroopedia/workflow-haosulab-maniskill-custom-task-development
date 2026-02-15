"""
Example: Minimal Custom Task

The smallest possible custom ManiSkill task — just a robot loaded into
a scene with no objects. Use this as a starting point when scaffolding
a new task.

Usage:
    import examples.minimal_task
    import gymnasium as gym
    env = gym.make("MinimalTask-v1")
    obs, info = env.reset()
"""

from typing import Any, Union

import numpy as np
import sapien
import torch

from mani_skill.agents.robots.fetch.fetch import Fetch
from mani_skill.agents.robots.panda.panda import Panda
from mani_skill.envs.sapien_env import BaseEnv
from mani_skill.sensors.camera import CameraConfig
from mani_skill.utils import sapien_utils
from mani_skill.utils.registration import register_env
from mani_skill.utils.structs.types import SimConfig


@register_env("MinimalTask-v1", max_episode_steps=200)
class MinimalTaskEnv(BaseEnv):
    """Minimal task with just a robot — no objects or goals.

    Use this as a template for new task development.
    """

    SUPPORTED_ROBOTS = ["panda", "fetch"]
    agent: Union[Panda, Fetch]

    def __init__(self, *args, robot_uids="panda", **kwargs):
        super().__init__(*args, robot_uids=robot_uids, **kwargs)

    @property
    def _default_sim_config(self):
        return SimConfig()

    @property
    def _default_sensor_configs(self):
        pose = sapien_utils.look_at(eye=[0.3, 0, 0.6], target=[-0.1, 0, 0.1])
        return [
            CameraConfig(
                "base_camera", pose=pose, width=128, height=128, fov=np.pi / 2
            )
        ]

    @property
    def _default_human_render_camera_configs(self):
        pose = sapien_utils.look_at([0.6, 0.7, 0.6], [0.0, 0.0, 0.35])
        return CameraConfig(
            "render_camera", pose=pose, width=512, height=512, fov=1
        )

    def _load_agent(self, options: dict):
        super()._load_agent(options, sapien.Pose(p=[0, 0, 0]))

    def _load_scene(self, options: dict):
        pass  # No objects — override this for your task

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        pass  # No randomization needed for minimal task

    def evaluate(self):
        return {
            "success": torch.zeros(
                self.num_envs, device=self.device, dtype=bool
            ),
        }

    def _get_obs_extra(self, info: dict):
        return dict()

    def compute_dense_reward(self, obs: Any, action: torch.Tensor, info: dict):
        return torch.zeros(self.num_envs, device=self.device)

    def compute_normalized_dense_reward(
        self, obs: Any, action: torch.Tensor, info: dict
    ):
        max_reward = 1.0
        return (
            self.compute_dense_reward(obs=obs, action=action, info=info)
            / max_reward
        )
