from gymnasium.envs.registration import register, registry

from cleaning_robots_gym.envs.cleaning_robot_env import CleaningRobotEnv
from cleaning_robots_gym.utils.config import load_env_config

ENV_ID = "CleaningRobots-v0"
BENCHMARK_ENV_ID = ENV_ID


def _make_environment(*, scenario=None, grid_size=None, **kwargs):
    if scenario is None and grid_size is None:
        return CleaningRobotEnv(**kwargs)

    from cleaning_robots_gym.envs.benchmark_env import CleaningRobotsBenchmarkEnv

    return CleaningRobotsBenchmarkEnv(
        scenario="static" if scenario is None else scenario,
        grid_size=7 if grid_size is None else grid_size,
        **kwargs,
    )


def register_envs() -> None:
    """Register Cleaning Robots Gym environments with Gymnasium."""
    if ENV_ID not in registry:
        register(
            id=ENV_ID,
            entry_point="cleaning_robots_gym:_make_environment",
        )


register_envs()

__all__ = [
    "BENCHMARK_ENV_ID",
    "CleaningRobotEnv",
    "ENV_ID",
    "load_env_config",
    "register_envs",
]
