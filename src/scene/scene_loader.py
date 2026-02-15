"""
Scene loading utilities.

Provides helper functions for common scene-building patterns in ManiSkill
custom tasks: table scenes, primitive shapes, and URDF/mesh loading.

These helpers wrap ManiSkill's ActorBuilder and SceneBuilder APIs to reduce
boilerplate in custom task implementations.
"""

from typing import Optional, Tuple, Union

import numpy as np
import sapien

from mani_skill.envs.scene import ManiSkillScene
from mani_skill.utils.building import actors
from mani_skill.utils.building.actor_builder import ActorBuilder
from mani_skill.utils.scene_builder.table import TableSceneBuilder
from mani_skill.utils.structs.pose import Pose


def build_table_scene(
    env,
    robot_init_qpos_noise: float = 0.02,
) -> TableSceneBuilder:
    """Build a standard table scene with robot placement.

    Creates a floor, table, and positions the robot appropriately.

    Args:
        env: The ManiSkill environment instance (``self`` in task code).
        robot_init_qpos_noise: Noise added to robot initial joint positions.

    Returns:
        TableSceneBuilder: The initialized scene builder. Store this as
        ``self.table_scene`` and call ``self.table_scene.initialize(env_idx)``
        in ``_initialize_episode``.

    Example:
        >>> def _load_scene(self, options):
        ...     self.table_scene = build_table_scene(self, self.robot_init_qpos_noise)
    """
    table_scene = TableSceneBuilder(
        env=env, robot_init_qpos_noise=robot_init_qpos_noise
    )
    table_scene.build()
    return table_scene


def create_box_actor(
    scene: ManiSkillScene,
    half_size: Union[float, Tuple[float, float, float]],
    color: Tuple[float, float, float, float] = (0.2, 0.2, 0.8, 1.0),
    name: str = "box",
    body_type: str = "dynamic",
    initial_pose: Optional[sapien.Pose] = None,
) -> "Actor":
    """Create a box-shaped actor in the scene.

    Args:
        scene: The ManiSkill scene (``self.scene`` in task code).
        half_size: Half-extents of the box. Scalar for cube, or (x, y, z).
        color: RGBA color, each in [0, 1].
        name: Unique actor name.
        body_type: One of "dynamic", "static", "kinematic".
        initial_pose: Initial pose to avoid collisions during loading.

    Returns:
        The created Actor object.
    """
    if isinstance(half_size, (int, float)):
        half_size = (half_size, half_size, half_size)
    return actors.build_cube(
        scene,
        half_size=half_size[0] if len(set(half_size)) == 1 else half_size[0],
        color=np.array(color),
        name=name,
        body_type=body_type,
        initial_pose=initial_pose,
    )


def create_sphere_actor(
    scene: ManiSkillScene,
    radius: float,
    color: Tuple[float, float, float, float] = (0.8, 0.2, 0.2, 1.0),
    name: str = "sphere",
    body_type: str = "dynamic",
    initial_pose: Optional[sapien.Pose] = None,
) -> "Actor":
    """Create a sphere-shaped actor in the scene.

    Args:
        scene: The ManiSkill scene.
        radius: Sphere radius.
        color: RGBA color, each in [0, 1].
        name: Unique actor name.
        body_type: One of "dynamic", "static", "kinematic".
        initial_pose: Initial pose to avoid collisions during loading.

    Returns:
        The created Actor object.
    """
    builder = scene.create_actor_builder()
    builder.add_sphere_collision(radius=radius)
    builder.add_sphere_visual(radius=radius, material=sapien.render.RenderMaterial(
        base_color=np.array(color)
    ))
    if initial_pose is not None:
        builder.set_initial_pose(initial_pose)
    if body_type == "dynamic":
        return builder.build(name=name)
    elif body_type == "static":
        return builder.build_static(name=name)
    elif body_type == "kinematic":
        return builder.build_kinematic(name=name)
    else:
        raise ValueError(f"Unknown body_type: {body_type}")


def create_cylinder_actor(
    scene: ManiSkillScene,
    radius: float,
    half_length: float,
    color: Tuple[float, float, float, float] = (0.2, 0.8, 0.2, 1.0),
    name: str = "cylinder",
    body_type: str = "dynamic",
    initial_pose: Optional[sapien.Pose] = None,
) -> "Actor":
    """Create a cylinder-shaped actor in the scene.

    Args:
        scene: The ManiSkill scene.
        radius: Cylinder radius.
        half_length: Half the height of the cylinder.
        color: RGBA color, each in [0, 1].
        name: Unique actor name.
        body_type: One of "dynamic", "static", "kinematic".
        initial_pose: Initial pose to avoid collisions during loading.

    Returns:
        The created Actor object.
    """
    builder = scene.create_actor_builder()
    builder.add_capsule_collision(radius=radius, half_length=half_length)
    builder.add_capsule_visual(
        radius=radius,
        half_length=half_length,
        material=sapien.render.RenderMaterial(base_color=np.array(color)),
    )
    if initial_pose is not None:
        builder.set_initial_pose(initial_pose)
    if body_type == "dynamic":
        return builder.build(name=name)
    elif body_type == "static":
        return builder.build_static(name=name)
    elif body_type == "kinematic":
        return builder.build_kinematic(name=name)
    else:
        raise ValueError(f"Unknown body_type: {body_type}")
