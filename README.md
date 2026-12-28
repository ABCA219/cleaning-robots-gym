# Cleaning Robots Gym

![Accelerated PPO web replay on the 14×14 dynamic grid with fractional dirt and episode metrics](docs/media/cleaning-robots-v0.gif)

*PPO web replay on the 14×14 dynamic grid at the 20-million-step checkpoint, seed 8. Trace shows recent moves during the accelerated 2,000-step episode.* [Final frame](docs/media/cleaning-robots-v0.png)

A [Gymnasium](https://gymnasium.farama.org/) environment for a robot that navigates a grid, removes dirt, and recharges at a dock.

## Try the desktop viewer

Run from the repository root with Python 3.10 or newer and Tkinter.

```bash
python -m pip install ".[render]"
cleaning-robots-viewer
```

1. Click **Play** for random actions, or select an action and click **Step**.
2. Select **Custom layout**, set the grid size and seed, then click **Edit layout** to place the dock and obstacles. Click **Apply & reset**.
3. Open **Dynamics** to change movement or dirt growth. The viewer starts in **Continuous** mode, where cell colours vary with the dirt level. Try changing the mean dirt increase from `0.012` to `0.03`, then click **Apply & reset**.
4. Click **Save config** to save the layout, dynamics, and seed as `scenario.json`. Reopen it with **Load config** or run a seeded rollout from Python.

```bash
python examples/custom_layout.py --config scenario.json
```

## Use it from Python

Install the base package with `python -m pip install .`. Use `CleaningRobots-v0` with a desktop viewer config or select `scenario="static"` or `scenario="dynamic"` for the benchmark presets.

```python
import gymnasium as gym
import cleaning_robots_gym

config = {
    "docks": [(1, 2)],
    "obstacles": [(2, 3), (3, 4)],
    "spawn_events_per_step": 0.3,
}

with gym.make("CleaningRobots-v0", scenario="dynamic", grid_size=14, config=config) as env:
    observation, info = env.reset(seed=2026)
    env.action_space.seed(2026)
    observation, reward, terminated, truncated, info = env.step(env.action_space.sample())
```

Grid coordinates are 1-based `(row, column)` from the top-left. The action order is North, South, East, West, Clean, Charge, Stay. [Configuration and PPO training guide](docs/configuration.md) · [Benchmark appendix](docs/benchmark-appendix.md)

[Record a rollout as a GIF](docs/configuration.md#record-a-rollout) · [MIT License](LICENSE)
