# Benchmark appendix

[Install and customize the environment](../README.md) ·
[Configuration reference](configuration.md)

This appendix describes the dynamic benchmark: the environment preset, the
training and evaluation protocol, and the results. The training scripts, run
logs, and checkpoints are not part of this repository.

```python
import gymnasium as gym
import cleaning_robots_gym

env = gym.make("CleaningRobots-v0", scenario="dynamic", grid_size=14)
```

## Dynamic preset

| Setting | Value |
| --- | --- |
| Movement | A valid move succeeds with probability 0.8 |
| Dirt | Fixed initial dirt map; 0.18 expected dirt events per step across cleanable cells, each adding Uniform(0, 1) times a weight of 1.0, 0.6, 0.3, or 0 for a clean, low, medium, or high cell |
| Energy use | Grows as the battery empties (factor up to 1.25), with uniform noise of ±5% |
| Charging | 5 units per action at a dock, tapering above 80% of capacity to 30% of the nominal gain |
| Depletion | Relocation to the nearest dock with 5 units of battery and a penalty of 1,000 |
| Episode start | Robot at the dock, battery level sampled from Uniform(0, 100) |
| Episode end | Truncation at the horizon |

Exact options are listed in the [preset reference](configuration.md#paper-benchmark).

## Benchmark instances

Every grid has one dock in the top-left corner. Its obstacle layout and initial
dirt map are the same in every episode.

| Grid | Obstacles | Cleanable cells | Initial dirt | Horizon | Move energy | Clean energy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 7 × 7 | 5 | 43 | 36 | 500 | 0.896 | 1.792 |
| 14 × 14 | 14 | 181 | 163 | 2,000 | 0.224 | 0.448 |
| 20 × 20 | 28 | 371 | 357 | 4,000 | 0.110 | 0.220 |
| 25 × 25 | 44 | 580 | 558 | 6,500 | 0.070 | 0.141 |
| 40 × 40 | 112 | 1,487 | 1,487 | 10,000 | 0.027 | 0.054 |
| 50 × 50 | 175 | 2,324 | 2,260 | 15,000 | 0.018 | 0.036 |

## Training

PPO, TRPO, A2C, DQN, and discrete SAC are trained from scratch on each grid with
ten seeds (0 to 9), for 40 million environment transitions (10 million on the
7 × 7 grid). Each run uses eight parallel environments, separate policy and value
(or Q) networks with two hidden layers of 128 units and tanh activation, a
discount factor of 0.995, and a reward multiplier of 0.01. The same algorithm
settings are used on all grids.

## Evaluation protocol

The final model of each run is frozen and evaluated for ten episodes with reset
seeds 2026 to 2035. PPO, TRPO, A2C, and discrete SAC sample from their policy;
DQN takes the action with the highest estimated value. The random policy chooses
each of the seven actions with equal probability and uses the same reset seeds.

- **Remaining dirt** is `100 × total dirt / (maximum dirt per cell × cleanable cells)`
  at the end of the episode.
- **Depletions** counts relocation events in an episode.
- **Return** is the undiscounted sum of raw rewards. Compare it only within a grid,
  because the horizons differ.

For the learned policies, the ten episodes of each seed are averaged first, and
the table reports the mean over the ten seeds, with the standard deviation over
seeds for the remaining dirt. For the random policy, both are computed over its
ten episodes.

## Results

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

The [web viewer](https://abca219.github.io/cleaning-robots-web) shows one
recorded episode per policy and grid: the first evaluation episode (reset seed
2026) of the seed that leaves the least dirt in it, from the same final models as
the table. The random policy has no training seed.

## Dock offset and observation encoding

Let the robot be at row $i_t$, column $j_t$, and let the dock be at
$(i_D,j_D)$. Rows increase southward. East and north offsets are
$\Delta x_t=j_D-j_t$ and $\Delta y_t=i_t-i_D$. On an axis of length
$L>1$, the simulator quantizes the offset $\Delta$ as follows.

$$
\delta=\operatorname{sign}(\Delta)
        \left\lceil\Delta_{\max}|\Delta|/(L-1)\right\rceil.
$$

A zero offset gives zero. The benchmark uses $\Delta_{\max}=3$, and the policy
receives the east and north offsets divided by $\Delta_{\max}$.

The 14 inputs are row, column, battery level, the nine local statuses
(self, N, E, S, W, NW, NE, SE, SW), and the two dock offsets. The position and
battery features are $2(i_t-1)/(H-1)-1$, $2(j_t-1)/(W-1)-1$, and
$2b_t/B_{\max}-1$. For each local index $v$, use 0 for a blocked cell, 1 for a
dock, and $2+d_x$ for dirt $d_x$ in a cleanable cell. The encoded value is
$2v/(2+D_{\max})-1$. All inputs lie in $[-1,1]$.
