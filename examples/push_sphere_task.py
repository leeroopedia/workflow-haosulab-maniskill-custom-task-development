"""
Example: Push Sphere Task

A complete example of a custom ManiSkill task where a robot must push
a sphere to a goal region on a table. Demonstrates all six steps of
custom task development:

1. Environment class scaffolding with @register_custom_env
2. Scene loading with TableSceneBuilder and primitive shapes
3. Episode initialization with randomized object placement
4. Observation definition with TCP and object state
5. Reward shaping with staged reaching + placement rewards
6. Success conditions based on distance to goal

Usage:
    # Import this module to register the env, then use gym.make:
    import examples.push_sphere_task
    import gymnasium as gym
    env = gym.make("PushSphere-v1")
"""

from typing import Any, Union

import numpy as np
import sapien
import torch
from transforms3d.euler import euler2quat

from mani_skill.agents.robots.fetch.fetch import Fetch
from mani_skill.agents.robots.panda.panda import Panda
from mani_skill.envs.sapien_env import BaseEnv
from mani_skill.sensors.camera import CameraConfig
from mani_skill.utils import sapien_utils
from mani_skill.utils.building import actors
from mani_skill.utils.registration import register_env
from mani_skill.utils.scene_builder.table import TableSceneBuilder
from mani_skill.utils.structs import Pose
from mani_skill.utils.structs.types import Array, GPUMemoryConfig, SimConfig


@register_env("PushSphere-v1", max_episode_steps=100)
class PushSphereEnv(BaseEnv):
    """Push a sphere to a target goal region on a table.

    Task Description:
        The robot must push a sphere across the table surface to reach
        a circular goal region.

    Randomizations:
        - Sphere XY position sampled uniformly in [-0.1, 0.1]^2 on the table.
        - Goal region placed 0.15m in front of the sphere's initial position.

    Success Conditions:
        - Sphere center is within ``goal_radius`` of the goal region center
          (XY Euclidean distance) and the sphere remains on the table surface.
    """

    SUPPORTED_ROBOTS = ["panda", "fetch"]
    agent: Union[Panda, Fetch]

    # Task parameters
    goal_radius: float = 0.1
    sphere_radius: float = 0.025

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
    # Step 1: Simulation config
    # ------------------------------------------------------------------

    @property
    def _default_sim_config(self) -> SimConfig:
        return SimConfig(
            gpu_memory_config=GPUMemoryConfig(
                found_lost_pairs_capacity=2**25,
                max_rigid_patch_count=2**18,
            )
        )

    # ------------------------------------------------------------------
    # Step 2: Scene and object loading
    # ------------------------------------------------------------------

    @property
    def _default_sensor_configs(self):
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
    def _default_human_render_camera_configs(self):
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

    def _load_agent(self, options: dict):
        super()._load_agent(options, sapien.Pose(p=[-0.615, 0, 0]))

    def _load_scene(self, options: dict):
        # Build standard table scene
        self.table_scene = TableSceneBuilder(
            env=self, robot_init_qpos_noise=self.robot_init_qpos_noise
        )
        self.table_scene.build()

        # Build a dynamic sphere to push
        builder = self.scene.create_actor_builder()
        builder.add_sphere_collision(radius=self.sphere_radius)
        builder.add_sphere_visual(
            radius=self.sphere_radius,
            material=sapien.render.RenderMaterial(
                base_color=np.array([0.1, 0.5, 0.9, 1.0])
            ),
        )
        builder.set_initial_pose(sapien.Pose(p=[0, 0, self.sphere_radius]))
        self.sphere = builder.build(name="sphere")

        # Build a visual-only goal marker
        self.goal_region = actors.build_red_white_target(
            self.scene,
            radius=self.goal_radius,
            thickness=1e-5,
            name="goal_region",
            add_collision=False,
            body_type="kinematic",
            initial_pose=sapien.Pose(p=[0, 0, 1e-3]),
        )

    # ------------------------------------------------------------------
    # Step 3: Episode initialization
    # ------------------------------------------------------------------

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        with torch.device(self.device):
            b = len(env_idx)
            self.table_scene.initialize(env_idx)

            # Randomize sphere position on the table
            xyz = torch.zeros((b, 3))
            xyz[:, :2] = torch.rand((b, 2)) * 0.2 - 0.1
            xyz[:, 2] = self.sphere_radius
            self.sphere.set_pose(
                Pose.create_from_pq(p=xyz, q=[1, 0, 0, 0])
            )

            # Place goal region in front of sphere
            goal_xyz = xyz.clone()
            goal_xyz[:, 0] += 0.1 + self.goal_radius
            goal_xyz[:, 2] = 1e-3
            self.goal_region.set_pose(
                Pose.create_from_pq(
                    p=goal_xyz, q=euler2quat(0, np.pi / 2, 0)
                )
            )

    # ------------------------------------------------------------------
    # Step 4: Observation definition
    # ------------------------------------------------------------------

    def _get_obs_extra(self, info: dict):
        obs = dict(tcp_pose=self.agent.tcp.pose.raw_pose)
        if self.obs_mode_struct.use_state:
            obs.update(
                goal_pos=self.goal_region.pose.p,
                sphere_pose=self.sphere.pose.raw_pose,
            )
        return obs

    # ------------------------------------------------------------------
    # Step 5: Reward and success conditions
    # ------------------------------------------------------------------

    def evaluate(self):
        sphere_to_goal = torch.linalg.norm(
            self.sphere.pose.p[..., :2] - self.goal_region.pose.p[..., :2],
            dim=-1,
        )
        on_table = self.sphere.pose.p[..., 2] < (self.sphere_radius + 5e-3)
        is_success = (sphere_to_goal < self.goal_radius) & on_table
        return {"success": is_success}

    def compute_dense_reward(self, obs: Any, action: Array, info: dict):
        # Reaching: encourage TCP to approach behind the sphere
        push_pose_p = self.sphere.pose.p + torch.tensor(
            [-self.sphere_radius - 0.005, 0, 0], device=self.device
        )
        tcp_to_push = push_pose_p - self.agent.tcp.pose.p
        tcp_dist = torch.linalg.norm(tcp_to_push, dim=-1)
        reaching = 1.0 - torch.tanh(5.0 * tcp_dist)

        # Placement: encourage sphere toward goal (gated by reaching)
        reached = tcp_dist < 0.01
        sphere_to_goal = torch.linalg.norm(
            self.sphere.pose.p[..., :2] - self.goal_region.pose.p[..., :2],
            dim=-1,
        )
        placement = 1.0 - torch.tanh(5.0 * sphere_to_goal)

        reward = reaching + placement * reached

        # Success bonus
        reward[info["success"]] = 3.0
        return reward

    def compute_normalized_dense_reward(
        self, obs: Any, action: Array, info: dict
    ):
        return self.compute_dense_reward(obs=obs, action=action, info=info) / 3.0
