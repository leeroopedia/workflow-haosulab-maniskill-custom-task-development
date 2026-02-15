#!/usr/bin/env python3
"""
Run a custom ManiSkill task with random actions.

Interactive demo script for testing and visualizing custom task environments.
Supports both CPU and GPU backends, configurable observation and control modes,
and optional video recording.

Usage:
    # Basic CPU demo with visualization
    python scripts/run_task.py -e PushSphere-v1 --render-mode human

    # GPU-parallel test (16 environments)
    python scripts/run_task.py -e PushSphere-v1 -n 16 -b gpu

    # Record a video
    python scripts/run_task.py -e PushSphere-v1 --record-dir outputs/videos

    # See all options
    python scripts/run_task.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np

# Add project root to path so examples/ can be imported
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Import example tasks to register them with gymnasium
import examples.push_sphere_task  # noqa: F401 — registers PushSphere-v1
import examples.minimal_task  # noqa: F401 — registers MinimalTask-v1

from mani_skill.envs.sapien_env import BaseEnv
from mani_skill.utils.wrappers import RecordEpisode

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "-e", "--env-id",
        type=str,
        default="PushSphere-v1",
        help="Registered environment ID (default: PushSphere-v1)",
    )
    parser.add_argument(
        "-n", "--num-envs",
        type=int,
        default=1,
        help="Number of parallel environments (default: 1)",
    )
    parser.add_argument(
        "-b", "--sim-backend",
        type=str,
        default="auto",
        choices=["auto", "cpu", "gpu"],
        help="Simulation backend (default: auto)",
    )
    parser.add_argument(
        "-o", "--obs-mode",
        type=str,
        default="state",
        help="Observation mode: state, state_dict, rgbd, etc. (default: state)",
    )
    parser.add_argument(
        "-c", "--control-mode",
        type=str,
        default=None,
        help="Control mode (default: env default)",
    )
    parser.add_argument(
        "--render-mode",
        type=str,
        default="rgb_array",
        choices=["human", "rgb_array", "none"],
        help="Render mode (default: rgb_array)",
    )
    parser.add_argument(
        "--record-dir",
        type=str,
        default=None,
        help="Directory to save video recordings",
    )
    parser.add_argument(
        "--num-steps",
        type=int,
        default=200,
        help="Maximum steps to run (default: 200)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed (default: 42)",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress per-step output",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    render_mode = args.render_mode if args.render_mode != "none" else None

    logger.info("Creating environment: %s", args.env_id)

    env_kwargs = dict(
        obs_mode=args.obs_mode,
        control_mode=args.control_mode,
        render_mode=render_mode,
        num_envs=args.num_envs,
        sim_backend=args.sim_backend,
    )

    env: BaseEnv = gym.make(args.env_id, **env_kwargs)

    if args.record_dir:
        record_dir = str(Path(args.record_dir) / args.env_id)
        env = RecordEpisode(
            env,
            record_dir,
            info_on_video=False,
            save_trajectory=False,
        )
        logger.info("Recording to: %s", record_dir)

    logger.info("Observation space: %s", env.observation_space)
    logger.info("Action space: %s", env.action_space)

    obs, info = env.reset(seed=args.seed)
    np.random.seed(args.seed)

    if render_mode == "human":
        env.render()

    total_reward = 0.0
    for step in range(args.num_steps):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)

        reward_val = float(reward) if not hasattr(reward, "mean") else float(reward.mean())
        total_reward += reward_val

        if not args.quiet:
            logger.info(
                "Step %d | reward=%.3f | terminated=%s | truncated=%s",
                step,
                reward_val,
                terminated,
                truncated,
            )

        if render_mode == "human":
            env.render()

        done = terminated | truncated
        if hasattr(done, "any"):
            if done.any():
                break
        elif done:
            break

    logger.info(
        "Finished after %d steps | total_reward=%.3f",
        step + 1,
        total_reward,
    )
    env.close()


if __name__ == "__main__":
    main()
