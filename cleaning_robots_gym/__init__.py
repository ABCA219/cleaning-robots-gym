from gymnasium.envs.registration import register, registry

from cleaning_robots_gym.envs import CleaningRobotEnv
from cleaning_robots_gym.utils.config import load_env_config

ENV_ID = "CleaningRobots-v0"
BENCHMARK_ENV_ID = ENV_ID


def register_envs() -> None:
    """Register Cleaning Robots Gym environments with Gymnasium."""
    if ENV_ID not in registry:
        register(
            id=ENV_ID,
            entry_point="cleaning_robots_gym:CleaningRobotEnv",
        )


register_envs()

__all__ = [
    "BENCHMARK_ENV_ID",
    "CleaningRobotEnv",
    "ENV_ID",
    "load_env_config",
    "register_envs",
]
