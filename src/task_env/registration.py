"""
Environment registration helper.

Wraps ManiSkill's @register_env decorator with convenience defaults so that
custom task environments are automatically available via gym.make().

Usage:
    from src.task_env.registration import register_custom_env

    @register_custom_env("MyTask-v1", max_episode_steps=100)
    class MyTaskEnv(BaseCustomTaskEnv):
        ...
"""

from typing import List, Optional

from mani_skill.utils.registration import register_env


def register_custom_env(
    uid: str,
    max_episode_steps: int = 200,
    asset_download_ids: Optional[List[str]] = None,
    override: bool = False,
    **kwargs,
):
    """Register a custom ManiSkill environment.

    This is a thin wrapper around ``mani_skill.utils.registration.register_env``
    with sensible defaults.

    Args:
        uid: Unique environment identifier (e.g. ``"PushSphere-v1"``).
            Convention: ``<TaskName>-v<version>``.
        max_episode_steps: Maximum steps before truncation.
        asset_download_ids: List of asset IDs to auto-download.
        override: If True, allow re-registration of existing uid.
        **kwargs: Additional default keyword arguments passed to the env
            constructor.

    Returns:
        A class decorator that registers the environment.
    """
    if asset_download_ids is None:
        asset_download_ids = []
    return register_env(
        uid,
        max_episode_steps=max_episode_steps,
        asset_download_ids=asset_download_ids,
        override=override,
        **kwargs,
    )
