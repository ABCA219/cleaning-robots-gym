# The Cleaning Robot Gym

A [Gymnasium](https://gymnasium.farama.org/) environment for a robot that navigates a grid, removes dirt, and recharges at a dock.

![Accelerated PPO web replay on the 14x14 dynamic grid with fractional dirt and episode metrics](docs/media/cleaning-robots-v0.gif)

*PPO web replay on the 14x14 dynamic grid at the 40-million-step checkpoint, training seed 6. Trace shows recent moves during the accelerated 2,000-step episode.* [Final frame](docs/media/cleaning-robots-v0.png)

## Install from source

Use Python 3.10 or newer. Clone the repository and install it in editable mode.

```bash
git clone https://github.com/ABCA219/cleaning-robots-gym.git
cd cleaning-robots-gym
python -m pip install -e .
```

To use the package version cited in the paper, run `git checkout v0.1.0a3` in the cloned repository before installing.

## Customize a scenario

Copy the [example YAML](examples/scenario.yaml) to `scenario.yaml` and edit the grid, dock, obstacles, dirt, battery, or episode length. Run it from the repository root.

```bash
python examples/custom_layout.py --config scenario.yaml
```

The same file opens in the desktop viewer. See the [configuration reference](docs/configuration.md) for all supported settings.

## Try the desktop viewer

Use Python 3.10 or newer with Tkinter. Run these commands from the repository root.

```bash
python -m pip install -e ".[render]"
cleaning-robots-viewer
```

1. Click **Play** for random actions, or select an action and click **Step**.
2. Select **Custom layout**, set the grid size and seed, then click **Edit layout** to place the dock and obstacles. Click **Apply & reset**.
3. Open **Dynamics** to set the local observation rows and columns, episode timesteps, and simulation parameters. Click **Apply & reset**. When replaying a saved policy, use the same observation window as training.
4. Use **Load config** to open a `.json`, `.yaml`, or `.yml` training config, viewer export, or benchmark manifest. **Save config** exports the active scenario and seed as JSON.
5. Select **Speed** in steps per second and switch **Trace** on to see recent moves. The timeline seeks within the steps already simulated. Press **Play** or **Step** after seeking to continue from that point with the selected controller.

```bash
cleaning-robots-viewer --config scenario.yaml
```

## Use it from Python

The viewer and training use the same simulator. The default is the 7 × 7 dynamic preset. Select `scenario="dynamic"` for the paper's model with recurring dirt or `scenario="static"` for the control. The example below changes the grid, local view, dirt dynamics, and battery.

```python
import json

import gymnasium as gym
import cleaning_robots_gym

config = {
    "scenario": "dynamic",
    "grid_size": (8, 12),
    "local_view_size": (5, 3),
    "docks": [(1, 2)],
    "obstacles": [(2, 3), (3, 4)],
    "movement_success_probability": 0.90,
    "dmax": 2.5,
    "initial_dirt_range": (0.0, 2.5),
    "clean_power": 0.5,
    "dirt_event_probability": 0.01,
    "spawn_max": 0.25,
    "capacity": 60,
    "initial_battery": (30, 60),
    "charge_gain": 4,
    "alpha_global": 15,
    "max_steps": 1000,
}

with open("scenario.json", "w", encoding="utf-8") as file:
    json.dump(config, file, indent=2)

with gym.make("CleaningRobots-v0", config=config) as env:
    observation, info = env.reset(seed=2026)
    print(observation.shape)  # (20,) = 2 position + 1 battery + 15 cells + 2 dock offsets
    env.action_space.seed(2026)
    observation, reward, terminated, truncated, info = env.step(env.action_space.sample())
```

## Replay a trained policy

Use the same configuration for [PPO training](docs/configuration.md#train-on-a-saved-viewer-configuration) and playback. Save the checkpoint as `model.zip` and run:

```bash
python -m pip install -e ".[research]"
cleaning-robots-viewer --config scenario.json --algorithm ppo --model model.zip --seed 2026
```

For a notebook run, replace `scenario.json` with `manifest.json`. The viewer samples PPO actions by default. Set `--policy-seed` to repeat action sampling and `--seed` to repeat the environment reset. The [web viewer](https://abca219.github.io/cleaning-robots-web/) plays recorded episodes. Use the desktop viewer for your own configurations and checkpoints.

Grid coordinates are 1-based `(row, column)` from the top-left. The action order is North, South, East, West, Clean, Charge, Stay. [Configuration and PPO training guide](docs/configuration.md)

[Record a rollout as a GIF](docs/configuration.md#record-a-rollout) | [MIT License](LICENSE)

## Benchmark appendix

The [benchmark appendix](docs/benchmark-appendix.md) documents the six dynamic grid instances, algorithm settings, evaluation protocol, and final results.
