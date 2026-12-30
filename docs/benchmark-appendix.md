# Benchmark appendix

[The Cleaning Robot Gym](../README.md) | [Configuration reference](configuration.md)

This appendix documents the **dynamic cleaning-robot benchmark** reported in
the manuscript: the environment, six benchmark instances, training and
evaluation protocols, and final aggregate results. The static preset is a
separate control and is not included in the reported results.

## Contents

- [Use the benchmark](#use-the-benchmark)
- [Dynamic environment](#dynamic-environment)
- [Benchmark instances](#benchmark-instances)
- [Training protocol](#training-protocol)
- [Algorithm settings](#algorithm-settings)
- [Evaluation protocol](#evaluation-protocol)
- [Final results](#final-results)
- [Dock offset and observation encoding](#dock-offset-and-observation-encoding)
- [Reproducibility notes](#reproducibility-notes)

## Use the benchmark

Install the package from the repository root:

```bash
python -m pip install -e .
```

```python
import gymnasium as gym
import cleaning_robots_gym

with gym.make("CleaningRobots-v0", scenario="dynamic", grid_size=14) as env:
    observation, info = env.reset(seed=2026)
    print(observation.shape)  # (14,)
    print(env.action_space.n)  # 7
```

Use any of the six grid sizes listed below. Specify `scenario="dynamic"`
explicitly: passing only `grid_size` selects the static preset.
The package returns the original, unscaled rewards.

## Dynamic environment

Coordinates are 1-based `(row, column)`, beginning at the top-left.
The seven discrete actions, in index order 0–6, are North, South, East,
West, Clean, Charge, and Stay. The simulator tracks the entire dirt map;
the policy receives only its local observation and relative dock offsets.

| Parameter | Benchmark value |
| --- | --- |
| Dock and initial robot position | Top-left cell (1, 1) |
| Local observation window | 3 × 3 |
| Relative dock resolution | 3 |
| Successful valid movement | 0.8 (otherwise the robot stays in place) |
| Maximum dirt per cleanable cell | 3 |
| Dirt removed per Clean | Up to 1 unit |
| Initial dirt levels and probabilities | 0, 1, 2, 3 with probabilities 0.45, 0.25, 0.20, 0.10 |
| Layout and initial dirt map seeds | Base seed 2026 for each; layout and map fixed across episodes |
| Dirt event probability per cleanable cell per step | 0.18 / number of cleanable cells |
| Base dirt increment | Uniform(0, 1) |
| Increment weights | Clean: 1; low: 0.6; medium: 0.3; high: 0 |
| Dirt categories (d = dirt level) | Clean `d = 0`, low `0 < d < 1.2`, medium `1.2 ≤ d < 2.4`, high `2.4 ≤ d ≤ 3` |
| Battery capacity | 100 |
| Initial battery | Uniform(0, 100), sampled at each reset |
| Non-Charge consumption multiplier | `(1 + 0.25 × (1 − b / 100)) × ξ`, where `b` is the pre-action battery and `ξ` is drawn from Uniform(0.95, 1.05) |
| Nominal charging gain | 5 per step at a dock |
| Charging taper | Linear decrease above 80% to 30% of nominal gain at full capacity |
| Depletion | If a non-Charge action leaves the battery at zero, relocate to the nearest dock with 5 battery units and continue the episode |
| Episode end | Truncation at the instance horizon |

### Reward parameters

| Component | Value |
| --- | ---: |
| Movement cost | 0.005 |
| Cleaning cost | 0.1 |
| Local cleaning weight | 15 |
| Cleaning a clean cell penalty | 2 |
| Cleaning at a dock penalty | 2 |
| Charging cost | 0.05 |
| Charging at full battery penalty | 2 |
| Charging away from a dock penalty | 5 |
| Battery depletion penalty | 1,000 |
| Global remaining-dirt penalty weight | 20 |
| Global remaining-dirt penalty exponent | 0.5 |
| Additional blocked-move cost / Stay cost | 0 / 0 |

Cleaning a dirty cell earns `15 × dirt removed / 3 − 0.1` before the
global penalty. Cleaning a clean cell or a dock incurs the cleaning cost
and the corresponding extra penalty. Every action incurs the global
penalty `−20 × sqrt(total dirt after the step / (3 × cleanable cells))`.
The complete set of configurable options is in the
[configuration reference](configuration.md#paper-benchmark).

## Benchmark instances

All six grids have one dock, a fixed obstacle layout and a fixed initial
dirt map. The 7 x 7 grid uses five fixed obstacles. Larger grids use
spread layouts generated with seed 2026. Cleanable cells exclude the dock
and obstacles. Energy values are rounded to three decimals; Stay uses one
tenth of the base Move energy.

| Grid | Obstacles | Cleanable cells | Total initial dirt | Horizon (steps) | Base Move energy | Base Clean energy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 7 × 7 | 5 | 43 | 36 | 500 | 0.896 | 1.792 |
| 14 × 14 | 14 | 181 | 163 | 2,000 | 0.224 | 0.448 |
| 20 × 20 | 28 | 371 | 357 | 4,000 | 0.110 | 0.220 |
| 25 × 25 | 44 | 580 | 558 | 6,500 | 0.070 | 0.141 |
| 40 × 40 | 112 | 1,487 | 1,487 | 10,000 | 0.027 | 0.054 |
| 50 × 50 | 175 | 2,324 | 2,260 | 15,000 | 0.018 | 0.036 |

## Training protocol

| Setting | Reported value |
| --- | --- |
| Algorithms | PPO, TRPO, A2C, DQN, discrete SAC |
| Training seeds | 0–9 per algorithm and grid |
| Nominal environment transitions | 10 million on 7 x 7; 40 million on all other grids |
| Parallel environments | 8 |
| Network architecture | Separate policy and value (or Q) networks, each with two 128-unit hidden layers and tanh activations |
| Discount factor | 0.995 |
| Training reward multiplier | 0.01 |
| Hardware | CPU, one PyTorch thread per run |
| Model selection | Final model of each run; no performance-based checkpoint selection |

Each run starts from scratch. The settings stay fixed across grid sizes.
Rollout-based algorithms may complete their final rollout slightly beyond
the nominal transition budget. Reported returns use the original reward
units. At the time limit, the environment returns a truncation, not a
terminal transition.

Training uses Python 3.13, Gymnasium 1.2.0, NumPy 2.1.3,
PyTorch 2.11.0, Stable-Baselines3 2.9.2 and SB3-Contrib 2.9.2,
as reported in the paper.

## Algorithm settings

Rollout lengths are per environment; other step counts refer to environment
transitions. PPO, A2C and DQN use Stable-Baselines3, TRPO uses SB3-Contrib,
and discrete SAC uses the project implementation.

| Algorithm | Hyperparameters |
| --- | --- |
| PPO | Learning rate: 1e-4 to 1e-6 (linear); rollout: 256; minibatch: 256; epochs: 4; clip: 0.1; GAE λ: 0.995; target KL: 0.01; entropy coefficient: 0.03 to 0.003 (linear); value coefficient: 0.5; max gradient norm: 0.5 |
| TRPO | Value learning rate: 1e-3; rollout: 1,024; value batch: 256; value epochs: 10; GAE λ: 0.995; normalized advantages; max KL: 0.01; conjugate-gradient steps: 10; damping: 0.1; line-search steps: up to 10; factor: 0.8 |
| A2C | Learning rate: 3e-4; RMSProp; rollout: 256; GAE λ: 0.995; normalized advantages; entropy coefficient: 0.01; value coefficient: 0.5; max gradient norm: 0.5 |
| DQN | Learning rate: 1e-4; replay buffer: 100,000; batch: 128; learning starts: 1,000; one gradient step per 32 transitions; soft target update: 0.005 every 1,000 transitions; exploration: 1.0 to 0.05 over first 10%; max gradient norm: 10 |
| Discrete SAC | Policy, critic and temperature learning rates: 3e-4; two critics; replay buffer: 100,000; batch: 256; random actions for first 1,000 transitions; one gradient step per 8 transitions; target critic update rate: 0.005; initial temperature: 0.03; target entropy: 0.7 ln(7) |

GAE: generalized advantage estimation; KL: Kullback–Leibler divergence;
RMSProp: root mean square propagation.

## Evaluation protocol

Each final trained model is frozen and evaluated for ten episodes with
environment reset seeds 2026–2035. The same reset seeds are used by all
policies. The initial battery levels therefore match across policies.

| Policy | Action selection |
| --- | --- |
| PPO, TRPO, A2C, discrete SAC | Sample from the learned action distribution |
| DQN | Greedy action with the highest estimated Q-value |
| Random baseline | Uniformly sample all seven actions, without using the observation |

### Metrics and aggregation

- **Remaining dirt (F):** 100 × final total dirt / (maximum dirt per cell × cleanable cells).
- **Battery depletions (E):** number of relocation events in one episode.
- **Episode return (G):** undiscounted sum of the original per-step rewards.
  Compare returns within a grid because horizons differ.

For each learned policy, average the ten evaluation episodes of each training
seed first. Then compute the mean and standard deviation over the ten seed
averages. Each algorithm-grid combination contains 100 evaluation episodes.
The random policy has no training seed; its statistics are computed over ten
episodes per grid.

## Final results

The table reports the Figure 6 results. For remaining dirt, the table gives
the mean percentage of dirt capacity and its standard deviation in
percentage points. The depletion and return columns give means. The
table rounds return to the nearest reward unit. Figure 6 uses thousands
of reward units.

| Grid | Policy | Remaining dirt (% of capacity) | Depletions per episode | Return |
| --- | --- | ---: | ---: | ---: |
| 7 × 7 | Random | 38.69 ± 1.01 | 51.10 | -57,058 |
| 7 × 7 | PPO | 3.92 ± 0.18 | 0.02 | -2,309 |
| 7 × 7 | TRPO | 2.55 ± 0.33 | 0.00 | -1,923 |
| 7 × 7 | A2C | 4.41 ± 0.47 | 0.05 | -2,409 |
| 7 × 7 | DQN | 28.65 ± 11.88 | 0.00 | -5,076 |
| 7 × 7 | Discrete SAC | 26.38 ± 10.03 | 0.00 | -4,911 |
| 14 × 14 | Random | 40.71 ± 1.26 | 33.80 | -58,954 |
| 14 × 14 | PPO | 2.25 ± 0.09 | 1.47 | -8,638 |
| 14 × 14 | TRPO | 2.30 ± 0.36 | 0.00 | -7,114 |
| 14 × 14 | A2C | 4.53 ± 5.36 | 0.18 | -9,209 |
| 14 × 14 | DQN | 25.58 ± 10.17 | 0.03 | -18,755 |
| 14 × 14 | Discrete SAC | 16.98 ± 1.88 | 0.03 | -16,641 |
| 20 × 20 | Random | 40.59 ± 1.31 | 27.70 | -78,801 |
| 20 × 20 | PPO | 2.42 ± 0.15 | 2.12 | -16,673 |
| 20 × 20 | TRPO | 2.65 ± 0.29 | 0.21 | -15,037 |
| 20 × 20 | A2C | 9.57 ± 5.57 | 1.45 | -27,658 |
| 20 × 20 | DQN | 44.94 ± 1.11 | 0.24 | -59,677 |
| 20 × 20 | Discrete SAC | 19.47 ± 1.98 | 0.00 | -34,937 |
| 25 × 25 | Random | 40.79 ± 1.32 | 31.60 | -115,017 |
| 25 × 25 | PPO | 2.39 ± 0.25 | 0.38 | -23,759 |
| 25 × 25 | TRPO | 6.94 ± 13.95 | 1.23 | -30,284 |
| 25 × 25 | A2C | 4.53 ± 3.34 | 0.89 | -31,736 |
| 25 × 25 | DQN | 37.88 ± 7.02 | 5.08 | -83,542 |
| 25 × 25 | Discrete SAC | 20.88 ± 3.86 | 2.79 | -62,341 |
| 40 × 40 | Random | 37.61 ± 1.47 | 14.40 | -140,806 |
| 40 × 40 | PPO | 2.80 ± 0.09 | 0.12 | -43,859 |
| 40 × 40 | TRPO | 3.05 ± 0.48 | 1.22 | -44,997 |
| 40 × 40 | A2C | 4.88 ± 1.19 | 0.14 | -53,778 |
| 40 × 40 | DQN | 36.95 ± 2.99 | 7.29 | -128,588 |
| 40 × 40 | Discrete SAC | 23.57 ± 2.10 | 4.87 | -102,309 |
| 50 × 50 | Random | 36.33 ± 1.00 | 13.60 | -200,338 |
| 50 × 50 | PPO | 4.13 ± 3.49 | 2.46 | -75,513 |
| 50 × 50 | TRPO | 3.28 ± 0.35 | 1.94 | -69,071 |
| 50 × 50 | A2C | 5.44 ± 1.29 | 0.87 | -82,809 |
| 50 × 50 | DQN | 33.51 ± 6.00 | 7.38 | -179,477 |
| 50 × 50 | Discrete SAC | 22.70 ± 1.89 | 6.60 | -150,294 |

The [web viewer](https://abca219.github.io/cleaning-robots-web/) illustrates
a single recorded episode per policy and grid. For learned policies, the
display selects the training seed with the least remaining dirt in the first
evaluation episode (reset seed 2026). These illustrative trajectories do not
replace the ten-seed averages. The random policy has no training seed.

## Dock offset and observation encoding

The nearest dock minimizes Manhattan distance. Ties follow the fixed
dock order. Let `(i_t, j_t)` be the robot's row and column and
`(i_D, j_D)` the dock's row and column. Rows increase southward. With
grid width `W`, height `H`, and benchmark resolution `Δ_max = 3`,
the two offsets are computed as follows.

```text
Δx = j_D − j_t
Δy = i_t − i_D
δ_east  = sign(Δx) × ceil(Δ_max × |Δx| / (W − 1))
δ_north = sign(Δy) × ceil(Δ_max × |Δy| / (H − 1))
```

The ceiling rounds the magnitude up and the sign preserves the direction.
A zero offset gives zero. The observation receives `δ_east / Δ_max`
and `δ_north / Δ_max`.

The 3 × 3 observation has 14 features. The first three are row, column
and current battery `b_t`. Nine local cell values follow in the order
self, N, E, S, W, NW, NE, SE, SW. The final two are the normalized dock
offsets. Here `B_max` is battery capacity and `D_max` is the maximum
dirt per cell. The raw cell code `v` is 0 for a blocked cell, 1 for a dock,
and `2 + dirt level` for a cleanable cell.

```text
row             = 2 × (i_t − 1) / (H − 1) − 1
column          = 2 × (j_t − 1) / (W − 1) − 1
battery         = 2 × b_t / B_max − 1
local cell      = 2 × v / (2 + D_max) − 1
```

All 14 features lie in `[-1, 1]`.

## Reproducibility notes

The Gymnasium package implements the benchmark environment and exposes
[configuration options](configuration.md) for independent experiments.
This appendix documents the settings, evaluation procedure and aggregate
results from the paper. The public Gym repository does not include the
original training logs or trained checkpoints.
