"""Check the installed environment; run with python -I to avoid checkout imports."""

import argparse
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path
import tempfile

import gymnasium as gym
from gymnasium.utils.env_checker import check_env
import numpy as np

import cleaning_robots_gym


def check_custom_layouts() -> None:
    config = {
        "scenario": "dynamic", "grid_size": (2, 2),
        "obstacles": [(2, 2)], "docks": [(1, 2)],
        "initial_dirt_levels": [], "dirt_event_probability": 1.,
        "spawn_min": 1., "spawn_max": 1., "dirt_weights": (1., 1., 1., 1.),
        "initial_battery": 100, "max_steps": 3,
    }
    with gym.make(cleaning_robots_gym.ENV_ID, config=config) as env:
        config["obstacles"].clear()
        obs, _ = env.reset(seed=42)
        assert env.observation_space.contains(obs)
        assert env.unwrapped.dock == (1, 2)
        for step in range(1, 4):
            obs, _, terminated, truncated, info = env.step(6)
            assert env.observation_space.contains(obs)
            assert info["obstacles"] == [(2, 2)]
            assert info["total_dirt"] == 2 * step
            assert not terminated and truncated == (step == 3)

    random_config = {
        "grid_size": (4, 5), "docks": 1, "obstacles": 7,
        "obstacle_placement": "uniform", "resample_docks": True, "resample_obstacles": True,
        "dirt_event_probability": 0, "initial_dirt_range": (0, 0),
    }
    with cleaning_robots_gym.CleaningRobotEnv(config=random_config) as env:
        obs, _ = env.reset(seed=21)
        dock, obstacles = env.dock, env.obstacles
        assert dock not in obstacles and len(obstacles) == 7
        repeated, _ = env.reset(seed=21)
        np.testing.assert_array_equal(obs, repeated)
        assert (env.dock, env.obstacles) == (dock, obstacles)
        assert env.step(6)[4]["total_dirt"] == 0


def check_benchmark_installation() -> None:
    config = {
        "docks": [(1, 2)],
        "obstacles": [(2, 2)],
        "initial_battery": (0., 0.),
        "max_steps": 2,
    }
    with gym.make(
        cleaning_robots_gym.ENV_ID,
        scenario="dynamic",
        grid_size=7,
        config=config,
        render_mode=None,
    ) as env:
        config["docks"].clear()
        obs, info = env.reset(seed=2026)
        assert env.observation_space.contains(obs)
        assert env.unwrapped.dock == (1, 2)
        assert info["initial_battery"] == 0.
        for step in (1, 2):
            obs, _, terminated, truncated, info = env.step(6)
            assert env.observation_space.contains(obs)
            assert info["action"] == "Stay"
            assert not terminated and truncated == (step == 2)
            if step == 1:
                assert info["battery_depleted"] and info["reward_parts"]["relocation"] == -1000.
                assert env.unwrapped.battery == 5.

    for config in (
        {"spawn_events_per_step": 100.0},
        {"spawn_events_per_step": 3.0, "dirt_hotspots": [(1, 2, 1, 2, 10_000)]},
    ):
        try:
            with gym.make(cleaning_robots_gym.ENV_ID, scenario="static", config=config):
                pass
        except ValueError as error:
            assert "per-cell probabilities" in str(error)
        else:
            raise AssertionError("Expected an invalid dirt-event probability to be rejected")


def check_model_configuration() -> None:
    config = {
        "local_view_size": (5, 3),
        "docks": [(1, 1), (4, 7)],
        "obstacles": [(2, 6)],
        "start_position": (3, 7),
        "dock_levels": "exact",
        "capacity": 40,
        "initial_battery": 20,
        "clean_energy": 2,
        "discharge_rise": 0,
        "consumption_noise": 0,
        "dmax": 2.5,
        "initial_dirt_levels": [(3, 7, 1.5)],
        "clean_power": 0.25,
        "dirt_event_probability": 0,
    }
    with gym.make(cleaning_robots_gym.ENV_ID, scenario="dynamic", grid_size=(4, 7), config=config) as env:
        obs, _ = env.reset(seed=42)
        assert obs.shape == (20,) and env.observation_space.contains(obs)
        assert obs[2] == 0
        window = obs[3:-2].reshape(5, 3)
        assert window[1, 0] == -1  # obstacle
        assert np.all(window[:, 2] == -1) and np.all(window[-1] == -1)
        np.testing.assert_allclose(window[3, 1], 2 / 4.5 - 1)
        np.testing.assert_allclose(obs[-2:], [0, -1 / 3])
        obs, reward, _, _, info = env.step(4)
        assert info["dirt_removed"] == 0.25 and info["total_dirt"] == 1.25
        np.testing.assert_allclose(obs[2], -0.1)
        np.testing.assert_allclose(obs[3:-2].reshape(5, 3)[2, 1], 2 * 3.25 / 4.5 - 1)
        np.testing.assert_allclose(reward, 15 * 0.25 / 2.5 - 0.1 - 20 * np.sqrt(1.25 / (25 * 2.5)))

    with gym.make(cleaning_robots_gym.ENV_ID, config={"local_view_size": (2, 4)}) as env:
        obs, _ = env.reset(seed=42)
        assert obs.shape == (13,) and env.observation_space.contains(obs)

    config = {
        "scenario": "dynamic",
        "grid_size": (2, 3),
        "obstacles": [],
        "capacity": 20,
        "initial_battery": 18,
        "charge_gain": 2,
        "charge_taper_start": 0.8,
        "charge_taper_floor": 0.5,
        "initial_dirt_levels": [(1, 2, 0.5), (1, 3, 1), (2, 1, 2)],
        "dmax": 3,
        "dirt_thresholds": (0.3, 0.6),
        "dirt_weights": (1, 0.5, 0.25, 0),
        "dirt_event_probability": 1,
        "spawn_min": 0.4,
        "spawn_max": 0.4,
    }
    with gym.make(cleaning_robots_gym.ENV_ID, config=config) as env:
        env.reset(seed=42)
        _, _, _, _, info = env.step(5)
        np.testing.assert_allclose(env.unwrapped.battery, 19.5)
        np.testing.assert_allclose(env.unwrapped.dirt.data, [0.7, 1.1, 2, 0.4, 0.4])
        np.testing.assert_allclose(info["exogenous_added"], 1.1)
        assert config["grid_size"] == (2, 3)


def check_installation(video: bool = False) -> None:
    env = cleaning_robots_gym.CleaningRobotEnv()
    try:
        check_env(env, skip_render_check=True)
    finally:
        env.close()

    # Identical seeds and actions must reproduce stochastic transitions.
    first = gym.make(cleaning_robots_gym.ENV_ID)
    second = gym.make(cleaning_robots_gym.ENV_ID)
    try:
        assert first.unwrapped.ACTIONS == ("N", "S", "E", "W", "Clean", "Charge", "Stay")
        obs1, _ = first.reset(seed=12345)
        obs2, _ = second.reset(seed=12345)
        np.testing.assert_array_equal(obs1, obs2)
        for action in [0, 1, 2, 3, 4, 5, 6] * 3:
            obs1, reward1, terminated1, truncated1, _ = first.step(action)
            obs2, reward2, terminated2, truncated2, _ = second.step(action)
            np.testing.assert_array_equal(obs1, obs2)
            assert (reward1, terminated1, truncated1) == (reward2, terminated2, truncated2)
            assert first.observation_space.contains(obs1)
            if terminated1 or truncated1:
                break
    finally:
        first.close()
        second.close()

    with gym.make(cleaning_robots_gym.ENV_ID, config={"initial_battery": 0, "start_position": (1, 2)}) as env:
        env.reset(seed=12345)
        base = env.unwrapped
        _, _, terminated, truncated, info = env.step(6)
        assert info["battery_depleted"] and info["manual_reset"]
        assert base.depletions == 1
        assert info["at_dock"] and info["battery"] == 5
        assert not terminated and not truncated and base.steps == 1

        env.reset(seed=12345)
        assert base.depletions == 0
        for step in range(500):
            _, _, terminated, truncated, _ = env.step(6)
            assert not terminated
            assert truncated == (step == 499)

    check_custom_layouts()
    check_benchmark_installation()
    check_model_configuration()

    if video:
        from gymnasium.wrappers import RecordVideo

        config = {"scenario": "dynamic", "grid_size": (8, 12), "local_view_size": (5, 3),
                  "docks": [(1, 1), (8, 12)], "obstacles": [(3, 4)], "dmax": 2.5}
        with gym.make(cleaning_robots_gym.ENV_ID, config=config) as training, gym.make(
            cleaning_robots_gym.ENV_ID, config=config, render_mode="rgb_array"
        ) as rendered:
            np.testing.assert_array_equal(training.reset(seed=42)[0], rendered.reset(seed=42)[0])
            for action in range(7):
                frame = rendered.render()
                assert frame.ndim == 3 and frame.shape[2] == 3
                obs, *outcome = rendered.step(action)
                expected, *reference = training.step(action)
                np.testing.assert_array_equal(obs, expected)
                assert outcome == reference
                np.testing.assert_array_equal(rendered.unwrapped.dirt.data, training.unwrapped.dirt.data)

        with tempfile.TemporaryDirectory() as folder:
            env = gym.make(cleaning_robots_gym.ENV_ID, render_mode="rgb_array")
            recorder = RecordVideo(env, video_folder=folder, episode_trigger=lambda _: True)
            try:
                recorder.reset(seed=12345)
                frame = recorder.render()
                assert frame.ndim == 3 and frame.shape[2] == 3
                assert frame.dtype == np.uint8 and np.ptp(frame) > 0
                for _ in range(8):
                    _, _, terminated, truncated, _ = recorder.step(4)
                    if terminated or truncated:
                        break
            finally:
                recorder.close()
            videos = list(Path(folder).glob("*.mp4"))
            assert videos and all(path.stat().st_size > 0 for path in videos)

    print(f"Installed cleaning-robots-gym {version('cleaning-robots-gym')} checks passed")
    print(f"Imported from {cleaning_robots_gym.__file__}")
    subprocess.run(
        [sys.executable, "-I", "-m", "cleaning_robots_gym", "--render-mode", "none", "--steps", "1"],
        check=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", action="store_true")
    check_installation(parser.parse_args().video)
