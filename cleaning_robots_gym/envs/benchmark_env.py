"""Cleaning robot MDP shared by training, evaluation and desktop rendering.

Cells use 1-based (row, column) coordinates. Row 1 is the northern edge.
"""
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Integral, Real
import random

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from cleaning_robots_gym.envs.common import defaults
from cleaning_robots_gym.envs.rendering import CleaningRobotRenderer
from cleaning_robots_gym.utils.config import load_env_config, load_viewer_config, training_options
from cleaning_robots_gym.utils.layouts import coordinate, grid_size as validate_size, local_window


# Values used in the paper per grid size: Move energy of the deterministic task and the horizon.
PAPER_SIZES = {7: (1., 500), 14: (.25, 2000), 20: (.1225, 4000), 25: (.0784, 6500), 40: (.03, 10_000),
               50: (.02, 15_000)}
# obstacles='paper': fixed 7x7 layout, and this many spread obstacles on the other sizes (about 7% of the cells).
PAPER_LAYOUT_7 = ((2, 4), (3, 6), (4, 2), (5, 5), (6, 3))
PAPER_OBSTACLE_COUNTS = {14: 14, 20: 28, 25: 44, 40: 112, 50: 175}


@dataclass
class TaskConfig:
    # Map
    grid_size: int | tuple[int, int] = 14
    local_view_size: tuple[int, int] = (3, 3)
    obstacles: object = 'paper'        # 'paper', a number of random obstacles, or a list of (row, column)
    obstacle_placement: str = 'spread'  # for a number: 'spread' (never touching) or 'uniform' (anywhere)
    docks: object = ((1, 1),)          # a list of (row, column), or a number of random docks
    resample_obstacles: bool = False   # True: new random obstacles in every episode
    resample_docks: bool = False       # True: new random dock cells in every episode
    layout_seed: int = 2026
    start_position: object = 'dock'    # 'dock' (the first one), 'random' (any free cell) or (row, column)
    dock_levels: object = 3            # relative dock distance: 1 (sign only) through exact offsets
    # Episode
    max_steps: int = 2000
    end_when_clean: bool = False       # True: the episode ends once no dirt is left
    # Dirt
    map_seed: int = 2026               # initial dirt map
    resample_dirt: bool = False        # True: a new initial dirt map in every episode
    dmax: float = 3.
    initial_dirt_probs: tuple = (.45, .25, .20, .10)
    initial_dirt_values: tuple | None = None
    initial_dirt_range: tuple | None = None
    initial_dirt_levels: list | None = None
    clean_power: float = 1.            # dirt levels removed by one Clean
    spawn_events_per_step: float = .18  # expected new-dirt events per step over the whole grid
    dirt_event_probability: float | None = None
    spawn_max: float = 1.
    spawn_min: float = 0.
    dirt_thresholds: tuple = (.4, .8)
    near_clean_fraction: float = .05
    dirt_weights: tuple = (1., .6, .3, 0.)  # size of a new-dirt event on a clean / low / medium / high cell
    dirt_hotspots: tuple = ()          # (row1, col1, row2, col2, factor): new dirt is factor times as likely there
    # Motion
    movement_success_probability: float = .8
    # Battery
    capacity: float = 100.
    initial_battery: tuple = (0., 100.)  # uniform per episode
    move_energy: float = .25
    clean_energy: float = .5
    stay_energy: float = .025
    charge_gain: float = 5.
    consumption_noise: float = .05     # consumption is multiplied by U(1-noise, 1+noise)
    discharge_rise: float = .25        # consumption grows linearly from 1 (full) to 1+rise (empty)
    charge_taper_start: float = .8     # full charging speed up to this state of charge
    charge_taper_floor: float = .3     # charging speed at 100%, as a fraction of charge_gain
    relocation_battery: float = 5.     # battery after being rescued to a dock
    # Reward
    move_cost: float = .005
    blocked_move_penalty: float = 0.
    stay_cost: float = 0.
    clean_cost: float = .1
    alpha_clean: float = 15.           # alpha_clean * removed / dmax
    waste_penalty: float = 2.          # Clean on a clean cell
    dock_clean_penalty: float = 2.
    charge_cost: float = .05
    full_charge_penalty: float = 2.
    away_charge_penalty: float = 5.    # Charge away from every dock
    relocation_cost: float = 1000.
    alpha_global: float = 20.          # -alpha_global * (remaining dirt fraction ** remaining_exponent)
    remaining_exponent: float = .5


def grid_shape(size):
    if isinstance(size, Integral) and not isinstance(size, bool):
        size = (size, size)
    if not isinstance(size, (tuple, list)) or len(size) != 2:
        raise ValueError("grid_size must be an integer or a (rows, columns) pair")
    rows, cols = validate_size(*size)
    if min(rows, cols) < 2:
        raise ValueError("Each grid dimension must be at least 2")
    return rows, cols


def make_task(grid_size, energy_divisor=1.116, **overrides):
    """TaskConfig values for one grid size: the paper values, with any field overridden (None keeps the default).

    Sizes outside the paper follow the same rule as sizes 14 to 25: the energy per step is inversely
    proportional to the number of cleanable cells and the horizon is 11 steps per cleanable cell.
    energy_divisor compensates the extra consumption of the noisy, state-of-charge dependent battery
    (use 1 for the deterministic task).
    """
    rows, cols = grid_shape(grid_size)
    grid_size = rows if rows == cols else (rows, cols)
    task = {key: value for key, value in overrides.items() if value is not None}
    if not np.isfinite(energy_divisor) or energy_divisor <= 0:
        raise ValueError("energy_divisor must be finite and positive")
    capacity = task.get("capacity", 100.)
    if not np.isfinite(capacity) or capacity <= 0:
        raise ValueError("capacity must be finite and positive")
    task.setdefault("initial_battery", (0., capacity))
    task.setdefault("relocation_battery", min(5., capacity))
    if isinstance(task["initial_battery"], Real):
        level = task["initial_battery"]
        task["initial_battery"] = (level, level)
    if "dirt_event_probability" in task and "spawn_events_per_step" in task:
        raise ValueError("Choose either dirt_event_probability or spawn_events_per_step")
    if "initial_dirt_probs" in task and ("initial_dirt_range" in task or "initial_dirt_levels" in task):
        raise ValueError("initial_dirt_probs requires categorical initial dirt")
    if "initial_dirt_values" in task and "initial_dirt_probs" not in task:
        count = len(task["initial_dirt_values"])
        if not count:
            raise ValueError("initial_dirt_values cannot be empty")
        task["initial_dirt_probs"] = (1. / count,) * count
    obstacles = task.get('obstacles', 'paper')
    docks = task.get('docks', ((1, 1),))
    dock_count = docks if isinstance(docks, Integral) else len(docks)
    if grid_size in PAPER_SIZES:
        move, horizon = PAPER_SIZES[grid_size]
    else:
        count = (round(.07 * rows * cols) if obstacles == 'paper'
                 else obstacles if isinstance(obstacles, Integral) else len(obstacles))
        free = max(1, rows * cols - count - dock_count)
        move, horizon = round(45.25 / free, 8), max(100, int(round(11 * free, -2)))
    energies = dict(move_energy=move, clean_energy=2 * move, stay_energy=round(.1 * move, 8))
    for name, value in energies.items():
        task.setdefault(name, round(value / energy_divisor, 8))
    task.setdefault('max_steps', horizon)
    task.setdefault('dock_levels', min(3, max(rows, cols) - 1))
    task['grid_size'] = grid_size
    return task


def connected(grid, obstacles):
    """True if every free cell can be reached from every other one with N/S/E/W moves."""
    rows, cols = grid_shape(grid)
    free = rows * cols - len(obstacles)
    start = next(((r, c) for r in range(1, rows + 1) for c in range(1, cols + 1) if (r, c) not in obstacles), None)
    if start is None:
        return False
    seen, queue = {start}, deque([start])
    while queue:
        row, column = queue.popleft()
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            cell = (row + dr, column + dc)
            if 1 <= cell[0] <= rows and 1 <= cell[1] <= cols and cell not in obstacles and cell not in seen:
                seen.add(cell)
                queue.append(cell)
    return len(seen) == free


def spread_obstacles(grid, count, rng, docks, candidates=40):
    """Single obstacles that never touch (not even diagonally), spread over the grid, away from the docks."""
    rows, cols = grid_shape(grid)
    cells = [(r, c) for r in range(1, rows + 1) for c in range(1, cols + 1)
             if all(max(abs(r - a), abs(c - b)) > 1 for a, b in docks)]
    chosen, taken = [], set()

    def free(cell):
        return all((cell[0] + dr, cell[1] + dc) not in taken for dr in (-1, 0, 1) for dc in (-1, 0, 1))

    while len(chosen) < count:
        pool = [cell for cell in rng.sample(cells, min(candidates, len(cells))) if free(cell)]
        if not pool:
            if not any(free(cell) for cell in cells):
                raise ValueError(f'{count} non-touching obstacles do not fit on a {rows}x{cols} grid; '
                                 "use fewer or obstacle_placement='uniform'")
            continue
        cell = pool[0] if not chosen else max(pool, key=lambda q: min(
            (q[0] - a) ** 2 + (q[1] - b) ** 2 for a, b in chosen))
        chosen.append(cell)
        taken.add(cell)
    return set(chosen)


def uniform_obstacles(grid, count, rng, docks):
    """Obstacles on any cell except the docks, keeping every free cell reachable."""
    rows, cols = grid_shape(grid)
    cells = [(r, c) for r in range(1, rows + 1) for c in range(1, cols + 1) if (r, c) not in docks]
    if count <= len(cells):
        for _ in range(100):
            chosen = set(rng.sample(cells, count))
            if connected(grid, chosen):
                return chosen
        chosen = set()  # dense layouts: add one obstacle at a time, in passes, while it keeps the grid connected
        order = rng.sample(cells, len(cells))
        added = True
        while added and len(chosen) < count:
            added = False
            for cell in order:
                if len(chosen) < count and cell not in chosen and connected(grid, chosen | {cell}):
                    chosen.add(cell)
                    added = True
        if len(chosen) == count:
            return chosen
    raise ValueError(f'{count} obstacles cannot be placed on a {rows}x{cols} grid with all free cells reachable')


class ArrayDirt:
    def __init__(self, values):
        self.keys = tuple(values)
        self.index = {p: i for i, p in enumerate(self.keys)}
        self.data = np.array(list(values.values()), dtype=float)

    def __getitem__(self, p):
        return self.data[self.index[p]]

    def __setitem__(self, p, value):
        self.data[self.index[p]] = value

    def values(self):
        return self.data

    def items(self):
        return zip(self.keys, self.data)

    def get(self, p, default=None):
        return self[p] if p in self.index else default


class CleaningRobotsBenchmarkEnv(gym.Env):
    """Gymnasium environment using the archived benchmark's action and observation encoding."""

    metadata = {"render_modes": ["human", "rgb_array", "ansi"], "render_fps": 8}
    ACTIONS = defaults.ACTIONS
    ACTION_LABELS = defaults.ACTION_LABELS
    LOCAL_OFFSETS = defaults.LOCAL_OFFSETS
    DELTAS = ((-1, 0), (1, 0), (0, 1), (0, -1))

    def __init__(self, *, scenario=None, grid_size=None, config=None, render_mode=None,
                 config_path=None, config_name=None):
        super().__init__()
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(f"Unsupported render mode: {render_mode}")
        self.render_mode = render_mode
        self._renderer = None
        self.render_source = "External controller"
        self.render_trail = []
        self.render_layout = "Custom layout"
        if config_path is not None or config_name is not None:
            if config_path is not None:
                base, _ = load_viewer_config(config_path)
            else:
                base = load_env_config(config_name)
            config = {**base, **(config or {})}
        if config is not None and not isinstance(config, Mapping):
            raise TypeError("config must be a mapping of task overrides")
        overrides = training_options(config or {}, scenario)
        if ("scenario" in overrides and scenario is not None) or ("grid_size" in overrides and grid_size is not None):
            raise ValueError("Specify scenario and grid_size only once, in config or as constructor arguments")
        scenario = overrides.pop("scenario", scenario)
        grid_size = overrides.pop("grid_size", grid_size)
        if scenario is None:
            scenario = "static" if grid_size is not None else "dynamic"
        if scenario not in ("static", "dynamic"):
            raise ValueError("scenario must be 'static' or 'dynamic'")
        self.scenario = scenario
        self.task_options = {"scenario": scenario, "grid_size": 7 if grid_size is None else grid_size, **overrides}
        if not overrides:
            self.render_layout = f"{scenario.capitalize()} preset"

        settings = {}
        if scenario == "static":
            settings.update(
                energy_divisor=1.,
                movement_success_probability=1.,
                consumption_noise=0.,
                discharge_rise=0.,
                charge_taper_floor=1.,
                relocation_cost=300.,
            )
            if overrides.get("dirt_event_probability") is None:
                settings["spawn_events_per_step"] = 0.
        settings.update(overrides)
        try:
            self.config = TaskConfig(**make_task(self.task_options["grid_size"], **settings))
        except TypeError as exc:
            raise ValueError(f"Invalid MDP configuration: {exc}") from exc
        c = self.config
        self.rows, self.cols = grid_shape(c.grid_size)
        self.local_view_size, self.LOCAL_OFFSETS = local_window(c.local_view_size)
        self._validate(c)
        self.max_steps = c.max_steps
        self.capacity = c.capacity
        self._axis_lengths = np.array([self.cols - 1, self.rows - 1])
        self.dock_levels = max(self.rows, self.cols) - 1 if c.dock_levels == 'exact' else int(c.dock_levels)
        self._dock_scale = self._axis_lengths if c.dock_levels == 'exact' else self.dock_levels
        self.cells = [(r, col) for r in range(1, self.rows + 1) for col in range(1, self.cols + 1)]
        self.obstacles, self.docks = None, None
        layout_id = self.rows if self.rows == self.cols else self.rows * 1000 + self.cols
        self._build_layout(c.layout_seed * 1000 + layout_id, new_obstacles=True, new_docks=True)
        self.action_space = spaces.Discrete(7)
        self.observation_space = spaces.Box(-1, 1, (5 + len(self.LOCAL_OFFSETS),), dtype=np.float32)
        self.pos = None

    def _validate(self, c):
        if not isinstance(c.max_steps, Integral) or isinstance(c.max_steps, bool) or c.max_steps < 1:
            raise ValueError('max_steps must be a positive integer')
        if not np.isfinite(c.capacity) or c.capacity <= 0:
            raise ValueError('capacity must be finite and positive')
        if not np.isfinite(c.dmax) or c.dmax <= 0:
            raise ValueError('dmax must be finite and positive')
        if not np.isfinite(c.clean_power) or c.clean_power <= 0:
            raise ValueError('clean_power must be positive')
        if not 0 <= c.near_clean_fraction <= 1:
            raise ValueError("near_clean_fraction must be in [0, 1]")
        if c.start_position not in ('dock', 'random') and not (
                isinstance(c.start_position, (tuple, list)) and len(c.start_position) == 2):
            raise ValueError("start_position must be 'dock', 'random' or (row, column)")
        for spot in c.dirt_hotspots:
            if (len(spot) != 5 or not (1 <= spot[0] <= spot[2] <= self.rows)
                    or not (1 <= spot[1] <= spot[3] <= self.cols) or not 0 <= spot[4] < np.inf):
                raise ValueError('A hotspot is (row1, col1, row2, col2, factor >= 0) inside the grid')
            coordinate(spot[:2], self.rows, self.cols)
            coordinate(spot[2:4], self.rows, self.cols)
        if c.dock_levels != 'exact' and (isinstance(c.dock_levels, bool) or not isinstance(c.dock_levels, Integral)
                                         or not 1 <= c.dock_levels < max(self.rows, self.cols)):
            raise ValueError("dock_levels must be 1 to the longest axis minus 1, or 'exact'")
        if c.obstacle_placement not in ('spread', 'uniform'):
            raise ValueError("obstacle_placement must be 'spread' or 'uniform'")
        if isinstance(c.obstacles, bool) or isinstance(c.docks, bool):
            raise ValueError("Obstacle and dock counts must be integers")
        if isinstance(c.obstacles, Integral) and c.obstacles < 0:
            raise ValueError('The number of obstacles cannot be negative')
        if ((c.resample_obstacles and not isinstance(c.obstacles, Integral)) or
                (c.resample_docks and not isinstance(c.docks, Integral))):
            raise ValueError('Resampling needs a number of random obstacles or docks, not a fixed list')
        if not 0 <= c.movement_success_probability <= 1:
            raise ValueError('movement_success_probability must be in [0, 1]')
        if not isinstance(c.initial_battery, (list, tuple)) or len(c.initial_battery) != 2 or not (
            0 <= c.initial_battery[0] <= c.initial_battery[1] <= c.capacity
        ):
            raise ValueError('initial_battery must be (low, high) within [0, capacity]')
        self._validate_initial_dirt(c)
        if len(c.dirt_thresholds) != 2 or not 0 < c.dirt_thresholds[0] < c.dirt_thresholds[1] <= 1:
            raise ValueError("dirt_thresholds must satisfy 0 < low < high <= 1")
        if np.shape(c.dirt_weights) != (4,) or not np.all(np.isfinite(c.dirt_weights)) or min(c.dirt_weights) < 0:
            raise ValueError('dirt_weights must be four nonnegative numbers')
        if not (0 <= c.consumption_noise < 1 and 0 <= c.discharge_rise < np.inf and 0 < c.charge_taper_start < 1
                and 0 <= c.charge_taper_floor <= 1 and c.spawn_events_per_step >= 0
                and 0 <= c.spawn_min <= c.spawn_max < np.inf):
            raise ValueError('Invalid battery or dirt dynamics')
        energies = (c.move_energy, c.clean_energy, c.stay_energy, c.charge_gain)
        if not np.all(np.isfinite(energies)) or min(energies) < 0:
            raise ValueError('Energies must be nonnegative')
        if not 0 <= c.relocation_battery <= c.capacity or not 0 < c.remaining_exponent < np.inf:
            raise ValueError('Invalid relocation_battery or remaining_exponent')
        rewards = (c.move_cost, c.blocked_move_penalty, c.stay_cost, c.clean_cost, c.alpha_clean,
                   c.waste_penalty, c.dock_clean_penalty, c.charge_cost, c.full_charge_penalty,
                   c.away_charge_penalty, c.relocation_cost, c.alpha_global)
        if not np.all(np.isfinite(rewards)) or min(rewards) < 0:
            raise ValueError("Reward weights and costs must be finite and nonnegative")
        if c.dirt_event_probability is not None and (not 0 <= c.dirt_event_probability <= 1 or c.dirt_hotspots):
            raise ValueError("dirt_event_probability must be in [0, 1] and requires no hotspots")

    def _validate_initial_dirt(self, c):
        modes = (c.initial_dirt_levels, c.initial_dirt_range, c.initial_dirt_values)
        if sum(mode is not None for mode in modes) > 1:
            raise ValueError("Choose one of initial_dirt_levels, initial_dirt_range or initial_dirt_values")
        if c.initial_dirt_levels is not None:
            if c.resample_dirt or c.resample_docks or c.resample_obstacles:
                raise ValueError("Fixed initial_dirt_levels require a fixed layout and dirt map")
            self._fixed_dirt = {}
            for entry in c.initial_dirt_levels:
                if len(entry) != 3:
                    raise ValueError("initial_dirt_levels expects (row, column, level) entries")
                cell = coordinate(entry[:2], self.rows, self.cols)
                if cell in self._fixed_dirt or not 0 <= entry[2] <= c.dmax:
                    raise ValueError("Initial dirt cells must be unique with levels in [0, dmax]")
                self._fixed_dirt[cell] = entry[2]
            return
        if c.initial_dirt_range is not None:
            bounds = c.initial_dirt_range
            if len(bounds) != 2 or not 0 <= bounds[0] <= bounds[1] <= c.dmax:
                raise ValueError("initial_dirt_range must be (low, high) within [0, dmax]")
            return
        probs = np.asarray(c.initial_dirt_probs, dtype=float)
        if probs.ndim != 1 or not np.all(np.isfinite(probs)) or np.any(probs < 0) or not np.isclose(probs.sum(), 1):
            raise ValueError("initial_dirt_probs must be nonnegative and sum to one")
        values = c.initial_dirt_values
        if values is None:
            if len(probs) == int(c.dmax) + 1 and c.dmax == int(c.dmax):
                values = np.arange(len(probs))
            elif len(probs) == 4:
                values = np.linspace(0, c.dmax, 4)
            else:
                raise ValueError("Provide initial_dirt_values for custom probabilities")
        self._dirt_values = np.asarray(values, dtype=float)
        if self._dirt_values.shape != probs.shape or not np.all(
            (self._dirt_values >= 0) & (self._dirt_values <= c.dmax)
        ):
            raise ValueError("Each probability needs a corresponding dirt value in [0, dmax]")
        self._dirt_probs = probs / probs.sum()

    def _inside(self, cells, name):
        cells = [coordinate(cell, self.rows, self.cols) for cell in cells]
        if len(set(cells)) != len(cells):
            raise ValueError(f'{name} must be distinct cells inside the grid')
        return cells

    def _build_layout(self, seed, new_obstacles, new_docks):
        """(Re)draw docks and obstacles. Listed cells are taken as they are."""
        c = self.config
        n = c.grid_size
        fixed = None  # obstacles that are already decided
        if c.obstacles == 'paper':
            count = PAPER_OBSTACLE_COUNTS.get(n, round(.07 * self.rows * self.cols))
            fixed = (set(PAPER_LAYOUT_7) if n == 7 else self.obstacles if self.obstacles is not None
                     else spread_obstacles(n, count, random.Random(seed), [(1, 1)]))
        elif not isinstance(c.obstacles, Integral):
            fixed = set(self._inside(c.obstacles, 'obstacles'))
        elif not new_obstacles:
            fixed = self.obstacles

        if not isinstance(c.docks, Integral):
            docks = self._inside(c.docks, 'docks')
        elif new_docks:
            pool = [p for p in self.cells if fixed is None or p not in fixed]
            if not 1 <= c.docks <= len(pool):
                raise ValueError('Invalid number of docks')
            docks = random.Random(seed + 1).sample(pool, c.docks)
        else:
            docks = self.docks
        if not docks:
            raise ValueError('At least one dock is needed')

        start = None
        if c.start_position not in ('dock', 'random'):
            start = self._inside([c.start_position], 'start_position')[0]
        if fixed is None:
            keep = docks if start is None or start in docks else docks + [start]
            place = spread_obstacles if c.obstacle_placement == 'spread' else uniform_obstacles
            fixed = place(n, c.obstacles, random.Random(seed), keep)
        if set(docks) & fixed:
            raise ValueError(f'Dock on an obstacle: {sorted(set(docks) & fixed)}')
        if start in fixed:
            raise ValueError(f'start_position {start} is on an obstacle')
        if not connected(n, fixed):
            raise ValueError('Some free cells cannot be reached; move or remove obstacles')

        dock_set = set(docks)
        cleanable_cells = [cell for cell in self.cells if cell not in fixed and cell not in dock_set]
        if not cleanable_cells:
            raise ValueError('No cell left to clean')
        if c.initial_dirt_levels is not None and not self._fixed_dirt.keys() <= set(cleanable_cells):
            raise ValueError("initial_dirt_levels must refer to cleanable cells")
        spawn_probability = c.dirt_event_probability
        if spawn_probability is None:
            spawn_probability = c.spawn_events_per_step / len(cleanable_cells)
        if c.dirt_hotspots:
            weight = np.ones(len(cleanable_cells))
            for row1, col1, row2, col2, factor in c.dirt_hotspots:
                for i, (row, col) in enumerate(cleanable_cells):
                    if row1 <= row <= row2 and col1 <= col <= col2:
                        weight[i] *= factor
            if not weight.sum():
                raise ValueError('The hotspots leave no cell where new dirt can appear')
            spawn_probability = c.spawn_events_per_step * weight / weight.sum()
        if not np.all(np.isfinite(spawn_probability) & (spawn_probability <= 1)):
            raise ValueError('spawn_events_per_step and dirt_hotspots must yield per-cell probabilities in [0, 1]')

        self.obstacles, self.docks = fixed, list(docks)
        self._dock_set = dock_set
        self.dock = self.docks[0]
        self.start = self.dock if start is None else start
        self.cleanable_cells = cleanable_cells
        self._spawn_probability = spawn_probability
        self._spawn_enabled = bool(np.any(spawn_probability))

    def _valid(self, p):
        return 1 <= p[0] <= self.rows and 1 <= p[1] <= self.cols and p not in self.obstacles

    def _nearest_dock(self):
        """Dock with the smallest Manhattan distance (obstacles ignored); ties go to the first listed."""
        if len(self.docks) == 1:
            return self.dock
        return min(self.docks, key=lambda d: abs(d[0] - self.pos[0]) + abs(d[1] - self.pos[1]))

    def _relative_dock(self):
        # East and north offsets to the nearest dock, rounded up to dock_levels steps per direction.
        dock = self._nearest_dock()
        delta = np.array([dock[1] - self.pos[1], self.pos[0] - dock[0]], dtype=float)
        if self.config.dock_levels == "exact":
            return delta
        return np.sign(delta) * np.ceil(self.dock_levels * np.abs(delta) / self._axis_lengths)

    def _obs(self):
        c = self.config
        row = (self.pos[0] - 1) * 2 / (self.rows - 1) - 1
        col = (self.pos[1] - 1) * 2 / (self.cols - 1) - 1
        battery = self.battery * 2 / c.capacity - 1
        local = []
        for dr, dc in self.LOCAL_OFFSETS:
            p = (self.pos[0] + dr, self.pos[1] + dc)
            status = 0. if not self._valid(p) else 1. if p in self._dock_set else 2. + self.dirt[p]
            local.append(2 * status / (2 + c.dmax) - 1)
        return np.array([row, col, battery, *local, *(self._relative_dock() / self._dock_scale)], dtype=np.float32)

    def _initial_dirt(self):
        c = self.config
        if c.initial_dirt_levels is not None:
            return ArrayDirt({cell: self._fixed_dirt.get(cell, 0.) for cell in self.cleanable_cells})
        seed = int(self.np_random.integers(2 ** 31)) if c.resample_dirt else c.map_seed
        rng = np.random.default_rng(seed)
        if c.initial_dirt_range is not None:
            values = rng.uniform(*c.initial_dirt_range, size=len(self.cleanable_cells))
        else:
            values = rng.choice(self._dirt_values, size=len(self.cleanable_cells), p=self._dirt_probs)
        return ArrayDirt(dict(zip(self.cleanable_cells, values)))

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        c = self.config
        if c.resample_obstacles or c.resample_docks:
            self._build_layout(int(self.np_random.integers(2 ** 31)), c.resample_obstacles, c.resample_docks)
        if c.start_position == 'random':
            free = [p for p in self.cells if p not in self.obstacles]
            self.pos = free[int(self.np_random.integers(len(free)))]
        else:
            self.pos = self.start
        self.battery = (float(c.initial_battery[0]) if c.initial_battery[0] == c.initial_battery[1]
                        else float(self.np_random.uniform(*c.initial_battery)))
        self.reset_battery = self.battery
        self.dirt = self._initial_dirt()
        self.initial_dirt = float(self.dirt.data.sum())
        self.steps = 0
        self.depletions = 0
        self.episode_return = 0.
        self.last_action = None
        self.last_reward = 0.
        self.previous_position = None
        self.previous_battery = None
        self.collision_position = None
        self.depletion_position = None
        if self.render_mode == "human":
            self.render()
        return self._obs(), {'initial_dirt': self.initial_dirt, 'initial_battery': self.reset_battery}

    def step(self, action):
        if self.pos is None:
            raise gym.error.ResetNeeded("Call reset() before step().")
        if not self.action_space.contains(action):
            raise ValueError('Action must be an integer in 0..6')
        a = int(action)
        c = self.config
        self.previous_position = self.pos
        self.previous_battery = self.battery
        self.collision_position = None
        self.depletion_position = None
        factor = 1.
        if a != 5:  # consumption multiplier of this step, from the battery before the action
            factor = 1. + c.discharge_rise * (1. - self.battery / c.capacity)
            if c.consumption_noise > 0:
                factor *= self.np_random.uniform(1. - c.consumption_noise, 1. + c.consumption_noise)
        parts = dict(move=0., blocked_move=0., clean=0., charge=0., relocation=0., global_cleanliness=0., stay=0.)
        removed = 0.
        blocked = slipped = False
        if a < 4:
            dr, dc = self.DELTAS[a]
            target = (self.pos[0] + dr, self.pos[1] + dc)
            blocked = not self._valid(target)
            if blocked:
                self.collision_position = target
            if not blocked:
                if c.movement_success_probability < 1:
                    slipped = self.np_random.random() >= c.movement_success_probability
                if not slipped:
                    self.pos = target
            parts['move'] = -c.move_cost
            if blocked:
                parts['blocked_move'] = -c.blocked_move_penalty
            self.battery = max(0., self.battery - factor * c.move_energy)
        elif a == 4:
            parts['clean'] = -c.clean_cost
            if self.pos in self._dock_set:
                parts['clean'] -= c.dock_clean_penalty
            elif self.dirt[self.pos] > 0:
                removed = min(self.dirt[self.pos], c.clean_power)
                self.dirt[self.pos] -= removed
                parts['clean'] += c.alpha_clean * removed / c.dmax
            else:
                parts['clean'] -= c.waste_penalty
            self.battery = max(0., self.battery - factor * c.clean_energy)
        elif a == 5:
            parts['charge'] = -c.charge_cost
            if self.pos not in self._dock_set:
                parts['charge'] -= c.away_charge_penalty
            elif self.battery >= c.capacity:
                parts['charge'] -= c.full_charge_penalty
            else:
                above = max(0., self.battery / c.capacity - c.charge_taper_start) / (1. - c.charge_taper_start)
                gain = c.charge_gain * (1. - (1. - c.charge_taper_floor) * above)
                self.battery = min(c.capacity, self.battery + gain)
        else:
            parts['stay'] = -c.stay_cost
            self.battery = max(0., self.battery - factor * c.stay_energy)
        depleted = self.battery == 0 and a != 5  # any non-Charge action that ends at battery 0
        if depleted:
            self.depletion_position = self.pos
            self.pos = self._nearest_dock()
            self.battery = float(c.relocation_battery)
            self.depletions += 1
            parts['relocation'] = -c.relocation_cost
        exogenous = 0.
        dirt = self.dirt.data
        if self._spawn_enabled:
            hit = np.flatnonzero(self.np_random.random(dirt.size) < self._spawn_probability)
            if hit.size:
                old = dirt[hit]
                low, high = c.dirt_thresholds
                categories = np.where(old == 0, 0, np.where(old < low * c.dmax, 1,
                                                           np.where(old < high * c.dmax, 2, 3)))
                weight = np.asarray(c.dirt_weights)[categories]
                increment = self.np_random.random(hit.size) * (c.spawn_max - c.spawn_min)
                new = np.minimum(old + weight * (increment + c.spawn_min), c.dmax)
                exogenous = float((new - old).sum())
                dirt[hit] = new
        after = float(self.dirt.data.sum())
        denominator = c.dmax * len(self.cleanable_cells)
        parts['global_cleanliness'] = -c.alpha_global * (after / denominator) ** c.remaining_exponent
        self.steps += 1
        terminated = bool(c.end_when_clean and after == 0)
        truncated = not terminated and self.steps >= self.max_steps
        self.last_action = self.ACTIONS[a]
        self.last_reward = float(sum(parts.values()))
        self.episode_return += self.last_reward
        if self.render_mode == "human":
            self.render()
        return self._obs(), self.last_reward, terminated, truncated, {
            'battery': self.battery, 'at_dock': self.pos in self._dock_set, 'obstacles': sorted(self.obstacles),
            'action': self.ACTIONS[a], 'is_success': after == 0, 'total_dirt': after,
            'normalized_dirt': after / denominator, 'dirt_removed': removed, 'exogenous_added': exogenous,
            'reward_parts': parts, 'battery_depleted': depleted, 'manual_reset': depleted, 'blocked': blocked,
            'slipped': slipped,
            'clean_cell_fraction': int(np.count_nonzero(self.dirt.data == 0)) / len(self.cleanable_cells),
            'near_clean_cell_fraction': int(np.count_nonzero(self.dirt.data <= c.near_clean_fraction * c.dmax)) / len(self.cleanable_cells)}

    def render(self):
        if self.render_mode is None:
            return None
        if self._renderer is None:
            self._renderer = CleaningRobotRenderer()
        return self._renderer.render(self)

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
