"""
Base custom task environment scaffolding.

Provides a base class that extends ManiSkill's BaseEnv with common patterns
for custom task development: configurable robot selection, sim config defaults,
camera setup, and the full lifecycle of scene loading, episode initialization,
observation definition, and reward computation.

Usage:
    Subclass BaseCustomTaskEnv and override the methods marked with
    `_load_scene`, `_initialize_episode`, `evaluate`, `_get_obs_extra`,
    `compute_dense_reward`, and `compute_normalized_dense_reward`.
"""

from typing import Any, Dict, List, Optional, Union

import numpy as np
import sapien
import torch

from mani_skill.agents.robots.fetch.fetch import Fetch
from mani_skill.agents.robots.panda.panda import Panda
from mani_skill.envs.sapien_env import BaseEnv
from mani_skill.sensors.camera import CameraConfig
from mani_skill.utils import sapien_utils
from mani_skill.utils.structs.types import GPUMemoryConfig, SimConfig


class BaseCustomTaskEnv(BaseEnv):
    """Base class for custom ManiSkill task environments.

    Extends BaseEnv with sensible defaults and a documented lifecycle.
    Subclasses should override the abstract-like methods to define their
    specific task logic.

    Class Attributes:
        SUPPORTED_ROBOTS: List of robot uid strings this task supports.
        DEFAULT_EPISODE_STEPS: Default max episode steps if not overridden
            by the @register_env decorator.

    Args:
        robot_uids: Which robot(s) to load. Defaults to "panda".
        robot_init_qpos_noise: Standard deviation of noise added to the
            robot's initial joint positions for diversity.
        **kwargs: Forwarded to BaseEnv.__init__.
    """

    SUPPORTED_ROBOTS: List[str] = ["panda", "fetch"]
    DEFAULT_EPISODE_STEPS: int = 200

    agent: Union[Panda, Fetch]

    def __init__(
        self,
        *args,
        robot_uids: str = "panda",
        robot_init_qpos_noise: float = 0.02,
        **kwargs,
    ):
        self.robot_init_qpos_noise = robot_init_qpos_noise
        super().__init__(*args, robot_uids=robot_uids, **kwargs)

    # ------------------------------------------------------------------
    # Simulation configuration
    # ------------------------------------------------------------------

    @property
    def _default_sim_config(self) -> SimConfig:
        """Default GPU memory configuration for the task.

        Override this to tune memory allocation for tasks with many objects
        or complex collision geometry.
        """
        return SimConfig(
            gpu_memory_config=GPUMemoryConfig(
                found_lost_pairs_capacity=2**25,
                max_rigid_patch_count=2**18,
            )
        )

    # ------------------------------------------------------------------
    # Camera / sensor configuration
    # ------------------------------------------------------------------

    @property
    def _default_sensor_configs(self) -> List[CameraConfig]:
        """Default observation camera configuration.

        Returns a single 128x128 camera looking at the workspace.
        Override to add or change cameras for your task.
        """
        pose = sapien_utils.look_at(eye=[0.3, 0, 0.6], target=[-0.1, 0, 0.1])
        return [
            CameraConfig(
                "base_camera",
                pose=pose,
                width=128,
                height=128,
                fov=np.pi / 2,
                near=0.01,
                far=100,
            )
        ]

    @property
    def _default_human_render_camera_configs(self) -> CameraConfig:
        """High-definition camera for human rendering / video recording."""
        pose = sapien_utils.look_at([0.6, 0.7, 0.6], [0.0, 0.0, 0.35])
        return CameraConfig(
            "render_camera",
            pose=pose,
            width=512,
            height=512,
            fov=1,
            near=0.01,
            far=100,
        )

    # ------------------------------------------------------------------
    # Reconfiguration lifecycle
    # ------------------------------------------------------------------

    def _load_agent(self, options: dict) -> None:
        """Load the robot agent into the scene.

        Override to change the agent's initial base pose.
        """
        super()._load_agent(options, sapien.Pose(p=[0, 0, 0]))

    def _load_scene(self, options: dict) -> None:
        """Load scene objects (actors, articulations, fixtures).

        **Must be overridden** in subclasses. Use ActorBuilder,
        ArticulationBuilder, or SceneBuilder utilities here.
        """
        raise NotImplementedError(
            "Subclasses must implement _load_scene to define task objects."
        )

    # ------------------------------------------------------------------
    # Episode initialization
    # ------------------------------------------------------------------

    def _initialize_episode(
        self, env_idx: torch.Tensor, options: dict
    ) -> None:
        """Randomize object poses and task state at the start of each episode.

        **Must be overridden** in subclasses. Use batched tensor operations
        for GPU compatibility.

        Args:
            env_idx: Indices of parallel environments being reset.
            options: Options dict passed from env.reset().
        """
        raise NotImplementedError(
            "Subclasses must implement _initialize_episode for randomization."
        )

    # ------------------------------------------------------------------
    # Observations, rewards, success
    # ------------------------------------------------------------------

    def evaluate(self, obs: Any = None) -> Dict[str, torch.Tensor]:
        """Compute success and failure conditions.

        Returns:
            Dictionary with at least ``"success"`` (bool tensor of shape
            ``(num_envs,)``). Optionally includes ``"fail"``.
        """
        return {
            "success": torch.zeros(
                self.num_envs, device=self.device, dtype=bool
            ),
        }

    def _get_obs_extra(self, info: dict) -> Dict[str, torch.Tensor]:
        """Return task-specific observation tensors.

        These are merged into the observation under the ``"extra"`` key
        (state_dict mode) or concatenated (state mode).
        """
        return dict()

    def compute_dense_reward(
        self, obs: Any, action: torch.Tensor, info: dict
    ) -> torch.Tensor:
        """Compute per-environment dense reward signal.

        Returns:
            Float tensor of shape ``(num_envs,)``.
        """
        return torch.zeros(self.num_envs, device=self.device)

    def compute_normalized_dense_reward(
        self, obs: Any, action: torch.Tensor, info: dict
    ) -> torch.Tensor:
        """Compute normalized dense reward in [0, 1] range."""
        max_reward = 1.0
        return (
            self.compute_dense_reward(obs=obs, action=action, info=info)
            / max_reward
        )
