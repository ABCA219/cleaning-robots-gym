"""Run a seeded rollout on a custom map using the installed package."""

import argparse
from pathlib import Path

import gymnasium as gym

from cleaning_robots_gym import ENV_ID
from cleaning_robots_gym.utils.config import load_viewer_config


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="Training config, viewer export or benchmark manifest (JSON or YAML)")
    parser.add_argument("--seed", type=int, help="Override the seed saved by the viewer")
    args = parser.parse_args(argv)

    config = {
        "scenario": "dynamic",
        "grid_size": (4, 6),
        "docks": [(1, 2)],
        "obstacles": [(2, 3), (3, 4)],
        "movement_success_probability": 0.95,
        "initial_battery": 100,
        "dirt_event_probability": 0.02,
        "max_steps": 300,
    }
    seed = 42
    if args.config is not None:
        try:
            config, seed = load_viewer_config(args.config)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
    if args.seed is not None:
        seed = args.seed
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        parser.error("Seed must be a nonnegative integer.")

    with gym.make(ENV_ID, config=config) as env:
        horizon = env.unwrapped.max_steps
        obs, _ = env.reset(seed=seed)
        env.action_space.seed(seed)
        total_reward = 0.0
        for step in range(1, horizon + 1):
            _, reward, terminated, truncated, info = env.step(env.action_space.sample())
            total_reward += reward
            if terminated or truncated:
                break

        print(f"Seed: {seed}; steps: {step}; observation: {obs.shape}; return: {total_reward:.2f}")
        print(f"Remaining dirt: {info['total_dirt']}; obstacles: {info['obstacles']}")


if __name__ == "__main__":
    main()
