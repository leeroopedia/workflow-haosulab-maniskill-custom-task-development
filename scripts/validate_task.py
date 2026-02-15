#!/usr/bin/env python3
"""
Validate a custom ManiSkill task on CPU and GPU backends.

Runs automated checks to verify that the environment loads, resets,
steps, computes rewards, and evaluates success conditions without errors.

Usage:
    # Validate the example PushSphere task
    python scripts/validate_task.py -e PushSphere-v1

    # Validate with GPU backend (requires CUDA)
    python scripts/validate_task.py -e PushSphere-v1 --gpu

    # Validate a custom task (make sure to import it first)
    python scripts/validate_task.py -e MyTask-v1 --import-module my_tasks.my_env

    # See all options
    python scripts/validate_task.py --help
"""

import argparse
import importlib
import json
import logging
import sys
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Import example tasks
import examples.push_sphere_task  # noqa: F401
import examples.minimal_task  # noqa: F401

from src.utils.validation import validate_env_cpu, validate_env_gpu


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "-e", "--env-id",
        type=str,
        default="PushSphere-v1",
        help="Environment ID to validate (default: PushSphere-v1)",
    )
    parser.add_argument(
        "--gpu",
        action="store_true",
        help="Also run GPU backend validation (requires CUDA)",
    )
    parser.add_argument(
        "--num-gpu-envs",
        type=int,
        default=16,
        help="Number of GPU parallel environments (default: 16)",
    )
    parser.add_argument(
        "--num-steps",
        type=int,
        default=50,
        help="Steps per validation run (default: 50)",
    )
    parser.add_argument(
        "--import-module",
        type=str,
        default=None,
        help="Python module to import (to register custom envs)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed (default: 42)",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    if args.import_module:
        logger.info("Importing module: %s", args.import_module)
        importlib.import_module(args.import_module)

    results = {}

    # CPU validation
    logger.info("=" * 60)
    logger.info("Running CPU validation for: %s", args.env_id)
    logger.info("=" * 60)
    cpu_result = validate_env_cpu(
        args.env_id,
        num_steps=args.num_steps,
        seed=args.seed,
    )
    results["cpu"] = cpu_result

    if cpu_result["success"]:
        logger.info("CPU validation: PASSED")
    else:
        logger.error("CPU validation: FAILED - %s", cpu_result["error"])

    # GPU validation (optional)
    if args.gpu:
        logger.info("=" * 60)
        logger.info(
            "Running GPU validation for: %s (%d envs)",
            args.env_id,
            args.num_gpu_envs,
        )
        logger.info("=" * 60)
        gpu_result = validate_env_gpu(
            args.env_id,
            num_envs=args.num_gpu_envs,
            num_steps=args.num_steps,
            seed=args.seed,
        )
        results["gpu"] = gpu_result

        if gpu_result["success"]:
            logger.info("GPU validation: PASSED")
        else:
            logger.error("GPU validation: FAILED - %s", gpu_result["error"])

    # Summary
    logger.info("=" * 60)
    logger.info("Validation Summary")
    logger.info("=" * 60)
    logger.info(json.dumps(results, indent=2, default=str))

    all_passed = all(r["success"] for r in results.values())
    if all_passed:
        logger.info("All validations PASSED")
    else:
        logger.error("Some validations FAILED")
        sys.exit(1)


if __name__ == "__main__":
    main()
