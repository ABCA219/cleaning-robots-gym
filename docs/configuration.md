# Environment configuration

Training, the desktop viewer and video recording use the same
`CleaningRobots-v0` simulator. With the same configuration, reset seed
and actions, they produce the same observations, battery levels, dirt
maps and rewards. The [desktop viewer guide](../README.md#try-the-desktop-viewer)
shows how to edit a layout and save a scenario.

## Use one configuration for training and viewing

Start with the [example YAML](../examples/scenario.yaml) or save the
dictionary passed to `gym.make` as JSON or YAML. Use `scenario` to pick
a preset and `grid_size` to choose the grid dimensions. The viewer accepts the raw
mapping, a viewer export containing `config` and `seed`, or a paper
notebook's `manifest.json` containing `config` and `stage`. The notebook's
fixed energy and cleaning bounds are converted to scalar values. A
configuration with different bounds or incompatible reward rules raises
an error. Earlier desktop exports with `grid_rows` and `dirt_dynamics`
use a different model. Recreate those layouts with `grid_size`, `docks`
and `obstacles`.

```bash
python examples/custom_layout.py --config examples/scenario.yaml
cleaning-robots-viewer --config examples/scenario.yaml
cleaning-robots-viewer --config manifest.json --algorithm ppo --model last_model.zip --seed 2026
```

The viewer uses the file's seed unless overridden. For a manifest it
uses `training_seed` as a fallback. Pass the evaluation seed explicitly
to reproduce a rollout. The viewer samples policy actions by default.
Use `--policy-mode argmax` for deterministic predictions and
`--policy-seed` to control sampling. DQN uses greedy actions. The
viewer loads Stable-Baselines3 ZIP checkpoints and SB3-Contrib TRPO.
The paper's discrete SAC uses a separate PyTorch checkpoint format.

In the desktop viewer, **Dynamics** exposes `local_view_size` as rows and
columns and `max_steps` as episode timesteps. **Apply & reset** starts a new
episode, and **Save config** includes both settings. Keep the observation
window and its ordering consistent with the checkpoint's training config.

## Train on a saved viewer configuration

Install the research extra from the repository root with `python -m pip install -e ".[research]"`.
Save a layout as `scenario.json` in the viewer. The benchmark already
scales the policy inputs to `[-1, 1]`.

```python
import gymnasium as gym
from stable_baselines3 import PPO

from cleaning_robots_gym import ENV_ID
from cleaning_robots_gym.utils.config import load_viewer_config

config, seed = load_viewer_config("scenario.json")
with gym.make(ENV_ID, config=config) as env:
    model = PPO("MlpPolicy", env, seed=seed, device="cpu")
    model.learn(total_timesteps=10_000)
    model.save("model")
```

```bash
cleaning-robots-viewer --config scenario.json --algorithm ppo --model model.zip
```

For direct loading in Python, pass `config_path` to `gym.make`.

```python
import gymnasium as gym
from cleaning_robots_gym import ENV_ID

with gym.make(ENV_ID, config_path="examples/scenario.yaml") as env:
    obs, info = env.reset(seed=2026)
```

Pass a seed to `reset` to repeat the initial state, and seed the action
space to repeat random actions. To reuse the seed stored in the file,
use `load_viewer_config` as in the training example. The environment
enforces the configured `max_steps` horizon.

## Paper benchmark

The default is the 7 × 7 dynamic preset. Passing only `grid_size` selects the static preset.
For an explicit choice, construct `CleaningRobots-v0` with `scenario="static"` or
`scenario="dynamic"`. Both scenarios use the paper layout and horizon
for the selected `grid_size`. For both, the initial map seed is 2026,
initial battery is uniform on [0, 100], and depletion after a non-Charge
action returns the robot to a dock with a battery level of 5. The remaining
dirt penalty has exponent 0.5.

| Grid | Horizon | Static Move energy |
| --- | ---: | ---: |
| 7 x 7 | 500 | 1 |
| 14 x 14 | 2,000 | 0.25 |
| 20 x 20 | 4,000 | 0.1225 |
| 25 x 25 | 6,500 | 0.0784 |
| 40 x 40 | 10,000 | 0.03 |
| 50 x 50 | 15,000 | 0.02 |

| Setting | Static | Dynamic |
| --- | ---: | ---: |
| Move success probability | 1 | 0.8 |
| Expected dirt events per step across the map | 0 | 0.18 |
| Base energy divisor | 1 | 1.116 |
| Consumption noise | 0 | 0.05 |
| Maximum increase in consumption at low battery | 0 | 25% |
| Charge taper floor (fraction of the base gain) | 100% | 30% |
| Depletion cost | 300 | 1,000 |

## Customize the paper model

Use the [Python example](../README.md#use-it-from-python) as a starting point.
Pass `grid_size=14` for a square or `grid_size=(8, 12)` for 8 rows and
12 columns. Each axis must have at least two cells. Put the remaining
parameters in `config`. You can also put `scenario` and `grid_size`
inside the same dictionary for a self-contained configuration. For instance,
to change only the local view:

```python
import gymnasium as gym
import cleaning_robots_gym

with gym.make("CleaningRobots-v0", scenario="dynamic", grid_size=14,
              config={"local_view_size": (5, 3)}) as env:
    obs, info = env.reset(seed=2026)
    print(obs[3:-2].reshape(5, 3))
```

### Observation and layout

The observation has `5 + m * n` features for a window with `m` rows and
`n` columns. The first three are row, column and battery level. The last
two are offsets to the nearest dock, positive toward east and north.
The simulator uses Manhattan distance and breaks ties by dock order.
The benchmark scales all inputs to `[-1, 1]`.

The default `(3, 3)` uses the checkpoint order self, N, E, S, W, NW, NE,
SE, SW. Other windows use row-major order, from top left to bottom right.
For an even dimension the robot occupies the upper or left middle cell.
Cells outside the grid have the same status as obstacles. The default
window gives 14 features. Train a new policy when changing the window.

| Option | Meaning |
| --- | --- |
| `obstacles` | `"paper"`, a list of cells, or a random obstacle count. |
| `docks` | A list of dock cells or a random dock count. |
| `start_position` | `"dock"` (the first dock, default), `"random"` (any free cell), or a `(row, column)`. |
| `dock_levels` | Offset resolution from 1 to the longest axis minus one. Use `"exact"` for unrounded offsets scaled by each axis length minus one. |
| `obstacle_placement` | `"spread"` or `"uniform"` for random obstacle placement. |
| `resample_obstacles`, `resample_docks` | Regenerate the corresponding random layout at reset. |
| `movement_success_probability` | Probability that an attempted move to a free cell succeeds. |
| `end_when_clean` | Terminate the episode once no dirt is left. Otherwise it is only truncated at `max_steps`. |
| `max_steps` | Episode horizon, enforced by the environment. |
| `map_seed`, `layout_seed` | Seeds for the initial dirt map and generated layout. The 7 x 7 paper layout uses its five fixed obstacles. |

### Dirt and cleaning

| Option | Meaning |
| --- | --- |
| `dmax`, `clean_power` | Maximum dirt per cell and maximum removed per Clean. Both accept positive decimals. |
| `initial_dirt_range` | Draw continuous values uniformly between two bounds, e.g. `(0.2, 1.8)`. |
| `initial_dirt_values`, `initial_dirt_probs` | Sample specified levels, e.g. `(0, 0.5, 2.5)` with probabilities `(0.5, 0.3, 0.2)`. With values alone, sampling is uniform. With probabilities alone, use one per integer level or four for equally spaced levels from 0 to `dmax`. |
| `initial_dirt_levels` | Fixed `(row, column, level)` entries on cleanable cells. Unlisted cells start clean. Requires a fixed layout. |
| `resample_dirt` | Draw a new initial map at each reset for uniform or categorical sampling. |
| `dirt_event_probability` | Probability per cleanable cell per step, from 0 to 1. |
| `spawn_events_per_step` | Expected events across the map per step. The simulator divides this by the cleanable cell count. |
| `dirt_hotspots` | With the map-wide rate, use `(row1, col1, row2, col2, factor)` entries to redistribute event probabilities. Each probability must stay at most 1. |
| `spawn_min`, `spawn_max` | Bounds of the uniform base increment. Set both to the same value for a fixed increment. |
| `dirt_thresholds`, `dirt_weights` | Low-to-medium and medium-to-high boundaries as fractions of `dmax` (default `(0.4, 0.8)`). The four weights multiply the increment for clean, low, medium and high dirt respectively. |

Choose one initial dirt method and one event rate. Set the rate to zero
to disable new dirt. The simulator applies cleaning first, then adds
weighted increments up to `dmax`.

### Battery and reward

| Option | Meaning |
| --- | --- |
| `capacity`, `initial_battery` | Maximum battery level and a fixed starting value or uniform bounds. The default range is zero to capacity. |
| `move_energy`, `clean_energy`, `stay_energy` | Base consumption per action. Explicit values override the grid defaults. |
| `energy_divisor` | Positive divisor applied to the default energy costs only. |
| `discharge_rise`, `consumption_noise` | Extra consumption at zero battery and uniform random variation around the consumption factor. |
| `charge_gain`, `charge_taper_start`, `charge_taper_floor` | Base gain, fraction of capacity at which charging slows, and minimum fraction of the base gain. |
| `relocation_battery`, `relocation_cost` | Battery level and penalty after depletion on a non-Charge action. |
| `move_cost`, `blocked_move_penalty`, `stay_cost` | Movement, additional blocked-move and waiting costs. |
| `clean_cost`, `alpha_clean`, `waste_penalty`, `dock_clean_penalty` | Cleaning cost, weight on the fraction removed, and extra penalties for cleaning an empty cell or a dock. |
| `charge_cost`, `full_charge_penalty`, `away_charge_penalty` | Charging cost and extra penalties for charging at full capacity or away from a dock. |
| `alpha_global`, `remaining_exponent` | Weight and exponent of the remaining-dirt penalty after each step. |

Use `render_mode="rgb_array"` for frames, `"human"` for a window, or
`"ansi"` for text. Leave the mode unset during training. Rendering does
not sample from the simulator or alter the transition.

## Record a rollout

The README GIF comes from the browser replay of PPO on the 14 x 14 dynamic
grid at the 40M checkpoint, training seed 6. The commands below record your
own desktop Gym rollout.

From the repository root, use the saved configuration and the PPO checkpoint
trained with it in the [training example](#train-on-a-saved-viewer-configuration).

```bash
python -m pip install -e ".[research]"
python scripts/tools/record_video.py --config scenario.json --algorithm ppo --model_path model.zip --steps_per_episode 80 --gif logs/videos/preview.gif --gif_seconds 10 --gif_width 980
```

Gymnasium's `RecordVideo` saves an MP4 in `logs/videos/`. The `--gif` option
also saves a looping GIF and a still PNG. The recorder uses deterministic policy predictions and the seed in
`scenario.json`. Pass `--seed` to override it. To record random actions,
omit `--algorithm` and `--model_path`.
