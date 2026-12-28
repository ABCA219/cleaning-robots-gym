"""Interactive Tkinter viewer using the environment's RGB renderer."""

from __future__ import annotations

import argparse
from collections import deque
import sys
import json
from numbers import Integral
from pathlib import Path
from time import monotonic
from types import SimpleNamespace
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import gymnasium as gym
import numpy as np
from PIL import Image, ImageTk
from yaml import YAMLError

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cleaning_robots_gym
from cleaning_robots_gym.envs.common.defaults import ACTION_LABELS, LOCAL_OFFSETS
from cleaning_robots_gym.envs.rendering import CleaningRobotRenderer
from cleaning_robots_gym.utils.config import load_viewer_config
from cleaning_robots_gym.utils.layouts import validate_layout


PLAYBACK_RATES = (2, 10, 50, 200, 1000)


class LayoutEditor:
    def __init__(self, parent, rows, cols, docks, obstacles, on_apply):
        self.rows, self.cols = rows, cols
        self.docks = [cell for cell in docks if 1 <= cell[0] <= rows and 1 <= cell[1] <= cols]
        if not self.docks:
            self.docks = [(1, 1)]
        self.obstacles = {tuple(cell) for cell in obstacles if 1 <= cell[0] <= rows and 1 <= cell[1] <= cols}
        self.obstacles.difference_update(self.docks)
        self.on_apply = on_apply
        self.window = tk.Toplevel(parent)
        self.window.title("Custom layout")
        self.window.transient(parent)
        self.window.grab_set()
        self.tool = tk.StringVar(value="Obstacle")
        bar = ttk.Frame(self.window, padding=12)
        bar.pack(fill="x")
        for tool in ("Obstacle", "Dock", "Erase"):
            ttk.Radiobutton(bar, text=tool, value=tool, variable=self.tool).pack(side="left", padx=8)
        ttk.Button(bar, text="Clear", command=self.clear).pack(side="right")
        self.cell_size = max(12, min(48, (parent.winfo_screenheight() - 240) // rows,
                                     (parent.winfo_screenwidth() - 100) // cols))
        self.canvas = tk.Canvas(self.window, width=cols * self.cell_size + 36,
                                height=rows * self.cell_size + 36, background="#f6f7f9", highlightthickness=0)
        self.canvas.pack(padx=12)
        self.canvas.bind("<Button-1>", self.click)
        bottom = ttk.Frame(self.window, padding=12)
        bottom.pack(fill="x")
        self.summary = tk.StringVar()
        ttk.Label(bottom, textvariable=self.summary).pack(side="left")
        ttk.Button(bottom, text="Cancel", command=self.window.destroy).pack(side="right", padx=4)
        ttk.Button(bottom, text="Apply & reset", command=self.apply).pack(side="right", padx=4)
        self.draw()

    def clear(self):
        self.obstacles.clear()
        self.docks.clear()
        self.draw()

    def click(self, event):
        row, col = (event.y - 28) // self.cell_size + 1, (event.x - 28) // self.cell_size + 1
        if not (1 <= row <= self.rows and 1 <= col <= self.cols):
            return
        pos = (row, col)
        if self.tool.get() == "Dock":
            if pos not in self.docks:
                self.docks.append(pos)
            self.obstacles.discard(pos)
        elif self.tool.get() == "Erase":
            self.obstacles.discard(pos)
            if pos in self.docks:
                self.docks.remove(pos)
        elif pos not in self.docks:
            if pos in self.obstacles:
                self.obstacles.remove(pos)
            else:
                self.obstacles.add(pos)
        self.draw()

    def draw(self):
        self.canvas.delete("all")
        size = self.cell_size
        for row in range(1, self.rows + 1):
            self.canvas.create_text(14, 28 + (row - 0.5) * size, text=str(row), fill="#434f61")
        for col in range(1, self.cols + 1):
            self.canvas.create_text(28 + (col - 0.5) * size, 14, text=str(col), fill="#434f61")
        for row in range(1, self.rows + 1):
            for col in range(1, self.cols + 1):
                pos = (row, col)
                x, y = 28 + (col - 1) * size, 28 + (row - 1) * size
                fill = "#d3efdc" if pos in self.docks else "#434950" if pos in self.obstacles else "white"
                self.canvas.create_rectangle(x + 1, y + 1, x + size - 1, y + size - 1, fill=fill, outline="#c6d0de")
                if pos in self.docks:
                    self.canvas.create_text(x + size / 2, y + size / 2, text="D", fill="#22714a", font=("Segoe UI", 10, "bold"))
                elif pos in self.obstacles:
                    self.canvas.create_line(x + 4, y + 4, x + size - 4, y + size - 4, fill="white")
                    self.canvas.create_line(x + size - 4, y + 4, x + 4, y + size - 4, fill="white")
        self.summary.set(f"{self.rows} x {self.cols} | {len(self.docks)} docks | {len(self.obstacles)} obstacles")

    def apply(self):
        try:
            if not self.docks:
                raise ValueError("Place at least one dock.")
            obstacles = validate_layout(self.rows, self.cols, self.docks[0], sorted(self.obstacles))
            self.on_apply(self.docks, obstacles)
        except (ValueError, tk.TclError) as exc:
            messagebox.showerror("Invalid layout", str(exc), parent=self.window)
            return
        self.window.destroy()


class DynamicsEditor:
    """Edit the active environment's dynamics and observation window."""

    def __init__(self, parent, config, on_apply):
        self.on_apply = on_apply
        self.window = tk.Toplevel(parent)
        self.window.title("Dynamics")
        self.window.transient(parent)
        self.window.grab_set()
        panel = ttk.Frame(self.window, padding=14)
        panel.pack(fill="both", expand=True)
        panel.columnconfigure(1, weight=1)

        self.fields = {}
        rate_key = "dirt_event_probability" if config.dirt_event_probability is not None else "spawn_events_per_step"
        rate_label = "Dirt probability per cell" if rate_key == "dirt_event_probability" else "Expected dirt events per step"
        for row, (key, label) in enumerate((
            ("movement_success_probability", "Move success probability"),
            (rate_key, rate_label),
            ("spawn_min", "Minimum dirt increment"),
            ("spawn_max", "Maximum dirt increment"),
            ("clean_power", "Dirt removed per Clean"),
            ("charge_gain", "Base charge gain"),
        )):
            variable = tk.DoubleVar(self.window, value=getattr(config, key))
            self.fields[key] = variable
            self.add_field(panel, row, label, variable)

        rows, cols = config.local_view_size
        self.local_rows = tk.StringVar(self.window, value=str(rows))
        self.local_cols = tk.StringVar(self.window, value=str(cols))
        self.max_steps = tk.StringVar(self.window, value=str(config.max_steps))
        row = len(self.fields)
        self.add_field(panel, row, "Local observation rows", self.local_rows)
        self.add_field(panel, row + 1, "Local observation columns", self.local_cols)
        self.add_field(panel, row + 2, "Episode timesteps", self.max_steps)
        ttk.Label(panel, text="Use positive integers. Match the training window for a saved policy.",
                  wraplength=340).grid(row=row + 3, column=0, columnspan=2, sticky="w", pady=(6, 0))

        controls = ttk.Frame(panel)
        controls.grid(row=row + 4, column=0, columnspan=2, sticky="e", pady=(12, 0))
        ttk.Button(controls, text="Cancel", command=self.window.destroy).pack(side="right", padx=(6, 0))
        ttk.Button(controls, text="Apply & reset", command=self.apply).pack(side="right")

    @staticmethod
    def add_field(panel, row, label, variable):
        ttk.Label(panel, text=label).grid(row=row, column=0, sticky="w", pady=3)
        ttk.Entry(panel, textvariable=variable, width=9).grid(row=row, column=1, sticky="e", padx=(16, 0))

    def apply(self):
        try:
            options = {key: value.get() for key, value in self.fields.items()}
            options["local_view_size"] = (
                int(self.local_rows.get()), int(self.local_cols.get())
            )
            options["max_steps"] = int(self.max_steps.get())
            self.on_apply(options)
        except (ValueError, tk.TclError) as exc:
            message = "Enter a number in each field." if isinstance(exc, tk.TclError) else str(exc)
            messagebox.showerror("Invalid dynamics", message, parent=self.window)
            return
        self.window.destroy()


class PolicyViewer:
    def __init__(self, root, seed=2026, algorithm=None, model_path=None, initial_config=None,
                 policy_mode="sampled", policy_seed=4242):
        self.root = root
        self.seed = seed
        self.algorithm = algorithm
        self.policy_mode = policy_mode
        self.policy_seed = policy_seed
        self.model = None
        self.policy_label = f"{algorithm.upper()} policy" if model_path is not None else "Random policy"
        if model_path is not None:
            from stable_baselines3 import A2C, DQN, PPO, SAC

            models = {"a2c": A2C, "dqn": DQN, "ppo": PPO, "sac": SAC}
            if algorithm == "trpo":
                from sb3_contrib import TRPO

                models["trpo"] = TRPO
            self.model = models[algorithm].load(str(model_path), device="cpu")
        self.env = self.make_environment(initial_config)

        self.running = False
        self.finished = False
        self.timer = None
        self.frame = None
        self.photo = None
        self.action = tk.StringVar(value="Policy")
        self.source = tk.StringVar(value=self.policy_label)
        self.speed = tk.StringVar(value="2 steps/s")
        self.trace_on = False
        self.trace = deque(maxlen=3 * max(self.env.unwrapped.rows, self.env.unwrapped.cols))
        self.history = []
        self.timeline_step = tk.DoubleVar(value=0)
        self.step_label = tk.StringVar()
        active = self.env.unwrapped
        self.applied_mode = self.mode_for_config(active.config)
        self.layout_mode = tk.StringVar(value=self.applied_mode)
        self.rows = tk.IntVar(value=active.rows)
        self.cols = tk.IntVar(value=active.cols)
        self.obstacle_count = tk.IntVar(value=len(active.obstacles))
        self.seed_value = tk.IntVar(value=seed)
        self.custom_docks = list(active.docks)
        self.custom_obstacles = list(active.obstacles)
        active.render_layout = self.applied_mode
        root.title("CleaningRobots-v0 | Policy viewer")
        width = min(1040, root.winfo_screenwidth() - 60)
        height = min(860, root.winfo_screenheight() - 100)
        root.geometry(f"{width}x{height}")
        root.minsize(min(760, width), min(620, height))
        root.configure(background="#f6f7f9")
        style = ttk.Style(root)
        style.theme_use("clam")
        style.configure("TFrame", background="#f6f7f9")
        style.configure("TLabel", background="#f6f7f9", font=("Segoe UI", 10))
        style.configure("TButton", padding=(10, 7), font=("Segoe UI", 10))

        setup = ttk.Frame(root, padding=(18, 8))
        setup.pack(fill="x")
        ttk.Label(setup, text="Layout").pack(side="left", padx=(0, 8))
        self.mode_selector = ttk.Combobox(setup, textvariable=self.layout_mode, state="readonly", width=20,
                                         values=["Default layout", "Random layout", "Custom layout"])
        self.mode_selector.pack(side="left", padx=(0, 8))
        self.mode_selector.bind("<<ComboboxSelected>>", self.update_layout_controls)
        self.edit_button = ttk.Button(setup, text="Edit layout", command=self.edit_layout)
        self.edit_button.pack(side="left", padx=4)
        ttk.Button(setup, text="Apply & reset", command=self.apply_layout).pack(side="left", padx=4)
        ttk.Button(setup, text="Dynamics", command=self.edit_dynamics).pack(side="left", padx=4)
        settings = ttk.Frame(root, padding=(18, 0))
        settings.pack(fill="x")
        ttk.Button(settings, text="Save config", command=self.save_config).pack(side="right", padx=4)
        ttk.Button(settings, text="Load config", command=self.load_config).pack(side="right", padx=4)
        self.size_inputs = []
        for label, variable, upper in (("Rows", self.rows, 50), ("Columns", self.cols, 50),
                                        ("Obstacles", self.obstacle_count, 2499), ("Seed", self.seed_value, 2**32 - 1)):
            ttk.Label(settings, text=label).pack(side="left", padx=(0, 6))
            control = ttk.Spinbox(settings, from_=0 if label in ("Seed", "Obstacles") else 2,
                                  to=upper, textvariable=variable, width=10 if label == "Seed" else 5)
            control.pack(side="left", padx=(0, 14))
            self.size_inputs.append(control)
        self.update_layout_controls()
        ttk.Label(root, padding=(18, 3),
                  text="Load config: .json, .yaml, or .yml (training config, viewer export, or benchmark manifest)."
                  ).pack(anchor="w")

        bar = ttk.Frame(root, padding=(18, 12))
        bar.pack(fill="x")
        ttk.Label(bar, textvariable=self.source, width=14).pack(side="left", padx=(0, 12))
        self.action_choices = {label: name for name, label in self.env.unwrapped.ACTION_LABELS.items()}
        self.selector = ttk.Combobox(bar, textvariable=self.action, state="readonly", width=10,
                                     values=["Policy", *self.action_choices])
        self.selector.pack(side="left", padx=(0, 12))
        self.selector.bind("<<ComboboxSelected>>", lambda _: self.refresh())
        ttk.Button(bar, text="Reset", command=self.reset).pack(side="left", padx=4)
        self.play_button = ttk.Button(bar, text="Play", command=self.toggle)
        self.play_button.pack(side="left", padx=4)
        self.step_button = ttk.Button(bar, text="Step", command=self.step_once)
        self.step_button.pack(side="left", padx=4)
        ttk.Button(bar, text="Save PNG", command=self.save).pack(side="right")

        playback = ttk.Frame(root, padding=(18, 0, 18, 8))
        playback.pack(fill="x")
        ttk.Label(playback, text="Speed").pack(side="left", padx=(0, 6))
        speed = ttk.Combobox(playback, textvariable=self.speed, width=13, state="readonly",
                             values=[f"{rate} steps/s" for rate in PLAYBACK_RATES])
        speed.pack(side="left", padx=(0, 14))
        speed.bind("<<ComboboxSelected>>", self.change_speed)
        ttk.Label(playback, text="Timeline").pack(side="left", padx=(0, 6))
        self.timeline = ttk.Scale(playback, from_=0, to=1, variable=self.timeline_step)
        self.timeline.pack(side="left", fill="x", expand=True)
        self.timeline.bind("<ButtonPress-1>", lambda _: self.pause())
        self.timeline.bind("<ButtonRelease-1>", self.seek)
        self.timeline.bind("<KeyRelease>", self.seek)
        ttk.Label(playback, textvariable=self.step_label, width=22).pack(side="left", padx=(10, 0))
        self.trace_button = ttk.Button(playback, text="Trace: Off", command=self.toggle_trace)
        self.trace_button.pack(side="right")
        self.canvas = tk.Canvas(root, background="#f6f7f9", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", self.paint)
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.reset()

    def change_speed(self, _=None):
        self.next_step_at = monotonic()
        self.refresh()

    def playback_rate(self):
        return int(self.speed.get().split()[0])

    def toggle_trace(self):
        self.trace_on = not self.trace_on
        self.trace_button.configure(text="Trace: On" if self.trace_on else "Trace: Off")
        self.refresh()

    def update_layout_controls(self, _=None):
        mode = self.layout_mode.get()
        for control in self.size_inputs[:2]:
            control.configure(state="disabled" if mode == "Default layout" else "normal")
        self.size_inputs[2].configure(state="normal" if mode == "Random layout" else "disabled")
        self.edit_button.state(["!disabled"] if mode == "Custom layout" else ["disabled"])

    def dimensions(self):
        rows, cols = self.rows.get(), self.cols.get()
        if min(rows, cols) < 2:
            raise ValueError("Each grid dimension must be at least 2.")
        return rows, cols

    def edit_layout(self):
        self.pause()
        try:
            rows, cols = self.dimensions()
            LayoutEditor(self.root, rows, cols, self.custom_docks, self.custom_obstacles,
                         lambda docks, obstacles: self.apply_custom(rows, cols, docks, obstacles))
        except (ValueError, tk.TclError) as exc:
            messagebox.showerror("Invalid grid", str(exc), parent=self.root)

    def edit_dynamics(self):
        self.pause()
        DynamicsEditor(self.root, self.env.unwrapped.config, self.apply_dynamics)

    def apply_dynamics(self, config):
        self.replace_environment(config, self.applied_mode, self.seed_value.get())

    def apply_custom(self, rows, cols, docks, obstacles):
        config = {"grid_size": (rows, cols), "docks": list(docks), "obstacles": list(obstacles),
                  "resample_docks": False, "resample_obstacles": False}
        self.replace_environment(config, "Custom layout", self.seed_value.get())

    def apply_layout(self):
        self.pause()
        try:
            mode = self.layout_mode.get()
            seed = self.seed_value.get()
            if mode == "Default layout":
                config = {"grid_size": 7, "obstacles": "paper", "docks": [(1, 1)]}
            else:
                rows, cols = self.dimensions()
                if mode == "Custom layout":
                    self.apply_custom(rows, cols, self.custom_docks, self.custom_obstacles)
                    return
                config = {"grid_size": (rows, cols), "docks": [(1, 1)], "obstacles": self.obstacle_count.get(),
                          "obstacle_placement": "uniform", "layout_seed": seed}
            config.update(resample_docks=False, resample_obstacles=False)
            self.replace_environment(config, mode, seed)
        except (ValueError, tk.TclError) as exc:
            messagebox.showerror("Invalid configuration", str(exc), parent=self.root)

    @staticmethod
    def mode_for_config(config):
        if isinstance(config.obstacles, Integral):
            return "Random layout"
        if config.grid_size == 7 and config.obstacles == "paper" and config.docks == ((1, 1),):
            return "Default layout"
        return "Custom layout"

    def make_environment(self, config):
        env = gym.make(cleaning_robots_gym.ENV_ID, config=config, render_mode="rgb_array")
        if self.model is not None:
            from stable_baselines3.common.utils import check_for_correct_spaces

            try:
                if self.algorithm == "sac":
                    from cleaning_robots_gym.wrappers import ContinuousToDiscreteAction

                    env = ContinuousToDiscreteAction(env)
                check_for_correct_spaces(env, self.model.observation_space, self.model.action_space)
            except Exception:
                env.close()
                raise
        return env

    def replace_environment(self, config, mode, seed, *, merge=True):
        if isinstance(seed, bool) or not isinstance(seed, Integral) or seed < 0:
            raise ValueError("Seed must be a nonnegative integer.")
        options = dict(self.env.unwrapped.task_options) if merge else {}
        options.update(config)
        candidate = self.make_environment(options)
        try:
            obs, _ = candidate.reset(seed=seed)
            candidate.action_space.seed(seed)
        except Exception:
            candidate.close()
            raise
        self.pause()
        self.env.close()
        self.env, self.obs, self.seed = candidate, obs, seed
        if self.model is not None:
            self.model.set_random_seed(self.policy_seed)
        active = candidate.unwrapped
        self.applied_mode = mode or self.mode_for_config(active.config)
        active.render_layout = self.applied_mode
        self.layout_mode.set(self.applied_mode)
        self.rows.set(active.rows)
        self.cols.set(active.cols)
        self.seed_value.set(seed)
        self.custom_docks = list(active.docks)
        self.custom_obstacles = list(active.obstacles)
        self.obstacle_count.set(len(active.obstacles))
        self.update_layout_controls()
        self.history.clear()
        self.trace = deque(maxlen=3 * max(active.rows, active.cols))
        self.finished = False
        self.play_button.state(["!disabled"])
        self.step_button.state(["!disabled"])
        self.refresh()

    def save_config(self):
        path = filedialog.asksaveasfilename(parent=self.root, defaultextension=".json", filetypes=[("JSON", "*.json")])
        if path:
            data = {"environment": "CleaningRobots-v0", "mode": self.applied_mode,
                    "seed": self.seed, "config": self.env.unwrapped.task_options}
            try:
                Path(path).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
            except OSError as exc:
                messagebox.showerror("Save failed", str(exc), parent=self.root)

    def load_config(self):
        path = filedialog.askopenfilename(
            parent=self.root, title="Load training config, viewer export, or benchmark manifest",
            filetypes=[("Configuration files", ("*.json", "*.yaml", "*.yml"))],
        )
        if not path:
            return
        self.pause()
        try:
            config, seed = load_viewer_config(path)
            self.replace_environment(config, None, seed, merge=False)
        except (OSError, ValueError, KeyError, TypeError, YAMLError) as exc:
            messagebox.showerror("Invalid configuration", str(exc), parent=self.root)

    def pause(self):
        self.running = False
        if self.timer is not None:
            self.root.after_cancel(self.timer)
            self.timer = None
        self.play_button.configure(text="Play")

    def reset(self):
        self.pause()
        self.history.clear()
        self.restart_episode()
        self.refresh()

    def restart_episode(self):
        self.obs, _ = self.env.reset(seed=self.seed)
        self.env.action_space.seed(self.seed)
        if self.model is not None:
            self.model.set_random_seed(self.policy_seed)
        self.finished = False
        self.trace.clear()
        self.play_button.state(["!disabled"])
        self.step_button.state(["!disabled"])

    def seek(self, _=None):
        target = min(len(self.history), round(self.timeline_step.get()))
        if target == self.env.unwrapped.steps:
            return
        self.pause()
        # Replay controller choices from the reset seed to recover the simulator and policy RNG.
        if target < self.env.unwrapped.steps:
            self.restart_episode()
        for choice in self.history[self.env.unwrapped.steps:target]:
            self.transition(choice)
        self.refresh()

    def toggle(self):
        if self.running:
            self.pause()
        else:
            if self.finished:
                self.reset()
            self.running = True
            self.play_button.configure(text="Pause")
            self.next_step_at = monotonic()
            self.tick()

    def tick(self):
        self.timer = None
        if self.running:
            now = monotonic()
            interval = 1 / self.playback_rate()
            # Batch simulation steps and render at most once per UI tick.
            count = min(50, int((now - self.next_step_at) / interval) + 1) if now >= self.next_step_at else 0
            if count:
                self.next_step_at += count * interval
                self.advance(count)
            if self.running:
                delay = max(33, int(1000 * (self.next_step_at - monotonic())))
                self.timer = self.root.after(delay, self.tick)

    def step_once(self):
        self.pause()
        self.advance()

    def advance(self, count=1):
        if self.finished:
            return
        try:
            choice = self.action.get()
            del self.history[self.env.unwrapped.steps:]
            for _ in range(count):
                self.transition(choice)
                self.history.append(choice)
                if self.finished:
                    break
            self.refresh()
        except Exception as exc:
            self.pause()
            messagebox.showerror("Simulation error", str(exc), parent=self.root)

    def transition(self, choice):
        active = self.env.unwrapped
        previous = tuple(active.pos)
        if choice != "Policy":
            action = active.ACTIONS.index(self.action_choices[choice])
        elif self.model is None:
            action = self.env.action_space.sample()
        else:
            deterministic = self.policy_mode == "argmax" or self.algorithm == "dqn"
            action, _ = self.model.predict(self.obs, deterministic=deterministic)
            if self.algorithm != "sac":
                action = int(np.asarray(action).item())
        self.obs, _, terminated, truncated, _ = self.env.step(action)
        current = tuple(active.pos)
        self.trace.append((previous, current) if current != previous and active.depletion_position is None else None)
        self.finished = terminated or truncated
        if self.finished:
            self.pause()
            self.step_button.state(["disabled"])

    def refresh(self):
        source = self.policy_label if self.action.get() == "Policy" else "Manual control"
        self.source.set(source)
        active = self.env.unwrapped
        active.render_source = source
        self.timeline.configure(to=max(1, len(self.history)),
                                state="normal" if self.history else "disabled")
        self.timeline_step.set(active.steps)
        self.step_label.set(f"Step {active.steps:,} / {active.max_steps:,}")
        trail_length = min(self.trace.maxlen, max(8, 3 * self.playback_rate()))
        active.render_trail = [move for move in list(self.trace)[-trail_length:] if move] if self.trace_on else []
        self.frame = Image.fromarray(self.env.render())
        self.paint()

    def paint(self, _=None):
        if self.frame is None:
            return
        width, height = self.canvas.winfo_width(), self.canvas.winfo_height()
        if min(width, height) < 2:
            return
        scale = min(width / self.frame.width, height / self.frame.height)
        size = (max(1, int(self.frame.width * scale)), max(1, int(self.frame.height * scale)))
        self.photo = ImageTk.PhotoImage(self.frame.resize(size, Image.Resampling.LANCZOS), master=self.root)
        self.canvas.delete("frame")
        self.canvas.create_image(width // 2, height // 2, image=self.photo, tags="frame")

    def save(self):
        path = filedialog.asksaveasfilename(parent=self.root, defaultextension=".png",
                                          filetypes=[("PNG image", "*.png")], initialfile="cleaning-robots-v0.png")
        if path:
            try:
                self.frame.save(path)
            except OSError as exc:
                messagebox.showerror("Save failed", str(exc), parent=self.root)

    def close(self):
        self.pause()
        self.env.close()
        self.root.update_idletasks()
        self.root.destroy()


class CheckpointViewer:
    """Presentation controls; dynamics and policy come from the saved run."""
    def __init__(self, root, model, seed, policy_seed, mode):
        from experiments.stage1_debug import DebugSession
        self.root = root
        self.session = DebugSession(model, seed, policy_seed)
        self.renderer = CleaningRobotRenderer()
        self.running = False
        self.timer = None
        self.mode = tk.StringVar(value=mode)
        root.title(f'Cleaning robot | {self.session.path.parent.name} | {self.session.path.name}')
        bar = ttk.Frame(root, padding=10); bar.pack(fill='x')
        for label, callback in [('Play / Pause', self.toggle),('Step',self.step),('Reset',self.reset)]:
            ttk.Button(bar,text=label,command=callback).pack(side='left',padx=4)
        ttk.Combobox(bar,textvariable=self.mode,values=['sampled','argmax'],state='readonly',width=10).pack(side='left')
        self.status = ttk.Label(root); self.status.pack()
        self.picture = ttk.Label(root); self.picture.pack()
        root.protocol('WM_DELETE_WINDOW',self.close)
        self.draw()

    def draw(self):
        e = self.session.env
        last = self.session.trace[-1] if self.session.trace else {}
        state = SimpleNamespace(
            render_mode="rgb_array", render_layout="Archived rollout", render_source="Saved policy",
            rows=e.rows, cols=getattr(e, "cols", e.rows), config=e.config, capacity=e.config.capacity,
            pos=e.pos, battery=e.battery, dirt=e.dirt, obstacles=e.obstacles,
            docks=getattr(e, "docks", [e.dock]), cleanable_cells=e.dirt,
            steps=e.steps, max_steps=e.max_steps, depletions=e.depletions,
            last_action=last.get("action"), last_reward=last.get("reward", 0.),
            episode_return=self.session.total_reward, previous_position=None, previous_battery=None,
            collision_position=None, depletion_position=None, ACTION_LABELS=ACTION_LABELS,
            LOCAL_OFFSETS=getattr(e, "LOCAL_OFFSETS", LOCAL_OFFSETS),
            local_view_size=getattr(e, "local_view_size", (3, 3)),
            _spawn_enabled=bool(getattr(e.config, "spawn_events_per_step", 0)
                                or max(getattr(e.config, "dirt_increment", (0,)))),
        )
        frame = Image.fromarray(self.renderer.render(state))
        frame.thumbnail((self.root.winfo_screenwidth()-80,self.root.winfo_screenheight()-180))
        self.photo = ImageTk.PhotoImage(frame)
        self.picture.configure(image=self.photo)
        self.status.configure(text=f'Step {e.steps}/{e.max_steps} | Dirt {sum(e.dirt.values()):.3f} | Battery {e.battery:.1f} | Reward {self.session.total_reward:.2f}' + (' | Horizon / episode finished' if self.session.finished else ''))

    def step(self):
        if not self.session.finished:
            self.session.advance(self.mode.get()); self.draw()

    def tick(self):
        self.timer = None
        if self.running:
            self.step()
            if self.session.finished: self.running = False
            else: self.timer = self.root.after(150,self.tick)

    def toggle(self):
        self.running = not self.running
        if self.running and self.timer is None: self.tick()

    def reset(self):
        self.running = False
        self.session.reset(); self.draw()

    def close(self):
        if self.timer is not None: self.root.after_cancel(self.timer)
        self.renderer.close(); self.session.env.close(); self.root.destroy()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="Training config, viewer export or benchmark manifest (JSON or YAML)")
    parser.add_argument("--seed", type=int, help="Override the scenario seed")
    parser.add_argument("--algorithm", choices=["a2c", "dqn", "ppo", "sac", "trpo"])
    checkpoint = parser.add_mutually_exclusive_group()
    checkpoint.add_argument("--model_path", "--model", "--model-path", type=Path)
    checkpoint.add_argument("--choose-model", action="store_true", help="Open a file picker for a saved checkpoint")
    parser.add_argument("--policy-mode", choices=['sampled','argmax'], default='sampled')
    parser.add_argument("--policy-seed", type=int, default=4242)
    args = parser.parse_args(argv)
    if args.seed is not None and args.seed < 0:
        parser.error("--seed must be nonnegative")
    if args.choose_model:
        chooser = tk.Tk()
        chooser.withdraw()
        try:
            selected = filedialog.askopenfilename(
                parent=chooser, title="Choose a saved checkpoint", filetypes=[("Model checkpoint", "*.zip")],
            )
        finally:
            chooser.destroy()
        if not selected:
            return 0
        args.model_path = Path(selected)
    if args.model_path is not None and not args.model_path.is_file():
        parser.error(f"Model not found: {args.model_path}")
    if args.config is None and args.model_path and (args.model_path.parent / "source_snapshot.py").exists() and not (
        args.model_path.parent / "manifest.json"
    ).is_file():
        root = tk.Tk()
        try:
            CheckpointViewer(root, args.model_path, args.seed if args.seed is not None else 1000000, args.policy_seed, args.policy_mode)
        except ModuleNotFoundError as exc:
            root.destroy()
            if exc.name in ("experiments", "experiments.stage1_debug"):
                parser.error("This checkpoint uses the archived experiment simulator. Open it from the research checkout.")
            raise
        except Exception:
            root.destroy()
            raise
        root.mainloop()
        return 0
    if args.model_path and args.algorithm is None:
        args.algorithm = "ppo"
    if bool(args.algorithm) != bool(args.model_path):
        parser.error("--algorithm and --model_path must be provided together")
    initial_config, seed = None, 2026
    path = args.config
    if path is None and args.model_path is not None:
        for folder in (args.model_path.parent, args.model_path.parent.parent):
            path = next((folder / name for name in ("manifest.json", "results.json") if (folder / name).is_file()), None)
            if path is not None:
                break
    if path is not None:
        try:
            initial_config, seed = load_viewer_config(path)
        except (OSError, ValueError, TypeError, YAMLError) as exc:
            parser.error(str(exc))
    if args.seed is not None:
        seed = args.seed
    root = tk.Tk()
    try:
        PolicyViewer(root, seed, args.algorithm, args.model_path, initial_config, args.policy_mode, args.policy_seed)
    except (ValueError, TypeError, ImportError) as exc:
        root.destroy()
        parser.error(str(exc))
    except Exception:
        root.destroy()
        raise
    root.mainloop()
    return 0


if __name__ == "__main__":
    main()
