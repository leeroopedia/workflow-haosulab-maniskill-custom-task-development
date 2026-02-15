# ManiSkill Custom Task Development

> A structured workflow for creating custom GPU-parallelizable robot manipulation task environments in ManiSkill.

## Overview

### What is this?

This repository provides a step-by-step framework for developing new task environments in ManiSkill, the GPU-accelerated robotics simulation platform. It guides you through the entire process — from registering an environment class to testing it with hundreds of parallel simulations on the GPU.

### Why use this?

Building a custom ManiSkill environment involves coordinating several interconnected pieces: environment registration, physics scene setup, randomized episode initialization, observation design, reward shaping, and GPU-parallel validation. Without a structured approach, it's easy to miss critical steps (like ensuring batched tensor operations for GPU compatibility) or spend time debugging issues that arise from incorrect lifecycle ordering. This workflow provides reusable utilities and documented patterns so you can focus on your task logic.

### When to use this?

Use this when you need to define a new manipulation, locomotion, or interaction task that is **not already provided** by ManiSkill's built-in task library. This is appropriate for:

**Example use cases:**
- Researchers developing custom benchmarks for robot learning
- Practitioners prototyping new robot skills in simulation
- Anyone needing a simulation environment with specific object arrangements, reward structures, or success criteria
- Teams that want to train RL/IL policies on a custom task with GPU-parallelized rollouts

---

## Quick Start

### Prerequisites

- Python 3.10+
- NVIDIA GPU with CUDA support (for GPU parallelization)
- ManiSkill 3.0+ with SAPIEN

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-haosulab-maniskill-custom-task-development.git
cd workflow-haosulab-maniskill-custom-task-development
pip install -r requirements.txt
```

### Basic Usage

```bash
# Run the example PushSphere task with random actions
python scripts/run_task.py -e PushSphere-v1 --render-mode rgb_array

# Open an interactive viewer
python scripts/run_task.py -e PushSphere-v1 --render-mode human

# Validate the task on CPU and GPU backends
python scripts/validate_task.py -e PushSphere-v1 --gpu
```

---

## Project Structure

```
workflow-haosulab-maniskill-custom-task-development/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── default_task.yaml          # Documented default parameters
├── src/
│   ├── __init__.py
│   ├── task_env/                  # Step 1: Environment scaffolding
│   │   ├── __init__.py
│   │   ├── base_custom_env.py     # Base class with lifecycle methods
│   │   └── registration.py        # @register_custom_env helper
│   ├── scene/                     # Step 2: Scene and object loading
│   │   ├── __init__.py
│   │   └── scene_loader.py        # Table scene, primitive shape builders
│   ├── observations/              # Step 4: Observation definition
│   │   ├── __init__.py
│   │   └── obs_utils.py           # Camera config and state obs helpers
│   ├── rewards/                   # Step 5: Reward computation
│   │   ├── __init__.py
│   │   └── reward_utils.py        # Reaching, placement, staged rewards
│   └── utils/                     # Steps 3 & 6: Randomization + validation
│       ├── __init__.py
│       ├── randomization.py       # Uniform sampling, placement samplers
│       └── validation.py          # CPU/GPU backend validation
├── examples/
│   ├── push_sphere_task.py        # Complete example: push a sphere to a goal
│   └── minimal_task.py            # Minimal skeleton for new tasks
├── scripts/
│   ├── run_task.py                # Interactive demo with random actions
│   └── validate_task.py           # Automated CPU/GPU validation
└── tests/
    ├── test_reward_utils.py       # Unit tests for reward functions
    └── test_randomization.py      # Unit tests for randomization
```

**Why this structure?** The directories map directly to the six workflow steps. `src/task_env/` handles environment scaffolding (Step 1), `src/scene/` handles scene loading (Step 2), and so on. This makes it easy to find the relevant code for each part of the development process, and the `examples/` directory shows how all the pieces fit together in practice.

---

## Configuration

The `config/default_task.yaml` file documents all configurable parameters. Key sections:

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `environment.env_id` | Registered environment ID | `"PushSphere-v1"` |
| `environment.max_episode_steps` | Steps before truncation | `100` |
| `environment.robot_uids` | Robot to use | `"panda"` |
| `simulation.sim_backend` | `"auto"`, `"cpu"`, or `"gpu"` | `"auto"` |
| `simulation.num_envs` | Parallel environments | `1` |
| `observation.obs_mode` | `"state"`, `"rgbd"`, etc. | `"state"` |
| `reward.reaching_temperature` | Reward sharpness for reaching | `5.0` |
| `reward.success_bonus` | Bonus on task success | `3.0` |
| `gpu_memory.found_lost_pairs_capacity` | GPU collision pair buffer | `2^25` |

---

## Detailed Usage

### Step-by-Step Guide

The workflow follows six sequential steps. Each step has a corresponding module in `src/`:

#### Step 1: Environment Class Scaffolding

Create a new Python file with a class that inherits from `BaseEnv` (or `BaseCustomTaskEnv`) and register it:

```python
from mani_skill.utils.registration import register_env
from mani_skill.envs.sapien_env import BaseEnv

@register_env("MyTask-v1", max_episode_steps=200)
class MyTaskEnv(BaseEnv):
    SUPPORTED_ROBOTS = ["panda", "fetch"]
    ...
```

See `examples/minimal_task.py` for the smallest working example.

#### Step 2: Scene and Object Loading

Override `_load_scene()` to add objects to the simulation:

```python
def _load_scene(self, options):
    # Use TableSceneBuilder for a standard table + robot setup
    self.table_scene = TableSceneBuilder(env=self)
    self.table_scene.build()

    # Add a dynamic cube
    self.cube = actors.build_cube(
        self.scene, half_size=0.02,
        color=[0.1, 0.3, 0.8, 1.0],
        name="cube", body_type="dynamic",
    )
```

The `src/scene/scene_loader.py` module provides convenience wrappers for common shapes.

#### Step 3: Episode Initialization

Override `_initialize_episode()` with **batched tensor operations** for GPU compatibility:

```python
def _initialize_episode(self, env_idx, options):
    with torch.device(self.device):
        b = len(env_idx)
        self.table_scene.initialize(env_idx)

        # Randomize cube position
        xyz = torch.zeros((b, 3))
        xyz[:, :2] = torch.rand((b, 2)) * 0.2 - 0.1
        xyz[:, 2] = 0.02  # half_size
        self.cube.set_pose(Pose.create_from_pq(p=xyz, q=[1, 0, 0, 0]))
```

Use `src/utils/randomization.py` helpers like `sample_uniform_xy()` and `create_uniform_placement_sampler()`.

#### Step 4: Observation Definition

Override `_get_obs_extra()` to add task-specific state:

```python
def _get_obs_extra(self, info):
    obs = dict(tcp_pose=self.agent.tcp.pose.raw_pose)
    if self.obs_mode_struct.use_state:
        obs["obj_pose"] = self.cube.pose.raw_pose
        obs["goal_pos"] = self.goal.pose.p
    return obs
```

Configure cameras via `_default_sensor_configs` — see `src/observations/obs_utils.py` for helpers.

#### Step 5: Reward and Success Conditions

Implement `evaluate()`, `compute_dense_reward()`, and `compute_normalized_dense_reward()`:

```python
def evaluate(self):
    dist = torch.linalg.norm(
        self.cube.pose.p[..., :2] - self.goal.pose.p[..., :2], dim=-1
    )
    return {"success": dist < 0.1}

def compute_dense_reward(self, obs, action, info):
    reaching = 1 - torch.tanh(5 * tcp_to_obj_dist)
    placement = 1 - torch.tanh(5 * obj_to_goal_dist)
    reward = reaching + placement * reached_mask
    reward[info["success"]] = 3.0
    return reward
```

The `src/rewards/reward_utils.py` module provides composable reward primitives.

#### Step 6: Testing and Validation

Test on both CPU and GPU backends:

```bash
# Quick smoke test with random actions
python scripts/run_task.py -e MyTask-v1

# Automated validation
python scripts/validate_task.py -e MyTask-v1 --gpu
```

### Advanced Options

| Flag | Description |
|------|-------------|
| `--sim-backend gpu` | Force GPU simulation backend |
| `--num-envs 64` | Run 64 parallel environments |
| `--obs-mode rgbd` | Use RGBD camera observations |
| `--record-dir outputs/` | Save video recordings |
| `--import-module my_tasks.env` | Import a custom module to register envs |

---

## Development

### Running Tests

```bash
# Run all unit tests
pytest tests/ -v

# Run specific test file
pytest tests/test_reward_utils.py -v
```

### Code Style

This project follows standard Python conventions:
- Type hints on function signatures
- Docstrings in Google style
- Batched tensor operations (no Python loops over environments)

---

## References

- [ManiSkill Repository](https://github.com/haosulab/ManiSkill) — The main ManiSkill framework
- [Custom Tasks Tutorial](https://maniskill.readthedocs.io/en/latest/user_guide/tutorials/custom_tasks/intro.html) — Official ManiSkill documentation for custom task creation
- [Advanced Custom Tasks](https://maniskill.readthedocs.io/en/latest/user_guide/tutorials/custom_tasks/advanced.html) — Heterogeneous objects, articulations, and advanced patterns
- [Loading Objects](https://maniskill.readthedocs.io/en/latest/user_guide/tutorials/custom_tasks/loading_objects.html) — URDF, MJCF, and mesh loading guide

---

## License

MIT License
