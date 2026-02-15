"""
Observation and camera configuration utilities.

Helpers for defining observation tensors and camera sensor placements
for custom ManiSkill environments.
"""

from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import sapien
import torch

from mani_skill.sensors.camera import CameraConfig
from mani_skill.utils import sapien_utils


def make_camera_config(
    uid: str,
    eye: Tuple[float, float, float],
    target: Tuple[float, float, float],
    width: int = 128,
    height: int = 128,
    fov: float = None,
    near: float = 0.01,
    far: float = 100.0,
    shader_pack: str = "minimal",
) -> CameraConfig:
    """Create a CameraConfig with a look-at pose.

    Convenience wrapper that combines ``sapien_utils.look_at`` with
    ``CameraConfig`` creation.

    Args:
        uid: Unique camera identifier.
        eye: Camera position (x, y, z).
        target: Point the camera looks at (x, y, z).
        width: Image width in pixels.
        height: Image height in pixels.
        fov: Field of view in radians. Defaults to pi/2 if None.
        near: Near clipping plane.
        far: Far clipping plane.
        shader_pack: Shader to use for rendering.

    Returns:
        Configured CameraConfig instance.
    """
    if fov is None:
        fov = np.pi / 2
    pose = sapien_utils.look_at(eye=list(eye), target=list(target))
    return CameraConfig(
        uid,
        pose=pose,
        width=width,
        height=height,
        fov=fov,
        near=near,
        far=far,
        shader_pack=shader_pack,
    )


def build_state_obs(
    env,
    info: dict,
    include_tcp: bool = True,
    extra_state: Optional[Dict[str, torch.Tensor]] = None,
) -> Dict[str, torch.Tensor]:
    """Build a standard state observation dictionary.

    Collects commonly needed observations for state-based control:
    TCP pose, and optional task-specific state data.

    Args:
        env: The ManiSkill environment instance (``self``).
        info: Info dict from ``evaluate()``.
        include_tcp: Whether to include the tool-center-point pose.
        extra_state: Additional task-specific state tensors to include
            when ``obs_mode`` uses state.

    Returns:
        Dictionary of observation tensors.
    """
    obs = dict()
    if include_tcp and env.agent is not None:
        obs["tcp_pose"] = env.agent.tcp.pose.raw_pose

    if extra_state is not None and env.obs_mode_struct.use_state:
        obs.update(extra_state)

    return obs
