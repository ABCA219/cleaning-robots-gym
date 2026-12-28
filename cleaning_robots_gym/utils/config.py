from copy import deepcopy
import json
from pathlib import Path
from typing import Any, Dict, Optional

import yaml


def load_env_config(
    config_name: Optional[str] = None,
    config_path: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Return independent benchmark defaults or load a JSON or YAML mapping."""
    if config_path is None and config_name in (None, "cleaning_robots_v0", "cleaning_robots_v0.yaml"):
        return {"scenario": "dynamic", "grid_size": 7}
    path = Path(config_path if config_path is not None else config_name)
    with path.open("r", encoding="utf-8") as file:
        data = json.load(file) if path.suffix.lower() == ".json" else yaml.safe_load(file)
    if not isinstance(data, dict):
        raise ValueError(f"Config file must contain a mapping: {path}")
    return data


def training_options(config, scenario=None):
    """Translate fixed bounds from the paper notebooks to the Gym parameters."""
    options = deepcopy(dict(config))
    if scenario is None and "reward_mode" in options and "spawn_events_per_step" in options:
        options.setdefault("scenario", "dynamic" if options["spawn_events_per_step"] else "static")
    for name in ("move_energy", "clean_energy", "stay_energy", "charge_gain", "cleaning_amount", "dirt_increment"):
        value = options.get(name)
        if isinstance(value, (tuple, list)):
            if len(value) != 2 or value[0] != value[1]:
                raise ValueError(f"{name} must have equal bounds for the paper model.")
            options[name] = value[0]
    if "cleaning_amount" in options:
        if "clean_power" in options:
            raise ValueError("Specify only one of clean_power and cleaning_amount.")
        options["clean_power"] = options.pop("cleaning_amount")
    for key, supported in (
        ("reward_mode", "remaining"), ("observation_mode", "local"),
        ("global_completion_bonus", 0), ("stagnation_beta", 0),
        ("replay_probability", 0), ("dirt_increment", 0),
    ):
        if options.pop(key, supported) != supported:
            raise ValueError(f"Unsupported training setting: {key}. Expected {supported!r}.")
    options.pop("stagnation_cap", None)
    return options


def load_viewer_config(path: str | Path) -> tuple[dict[str, Any], int]:
    """Read a training mapping, a benchmark manifest, or a saved viewer scenario."""
    path = Path(path)
    data = load_env_config(config_path=path)
    if "environment" in data and data["environment"] != "CleaningRobots-v0":
        raise ValueError("Expected a CleaningRobots-v0 configuration.")
    if "config" in data or "environment_config" in data:
        config = data.get("config", data.get("environment_config"))
        if not isinstance(config, dict):
            raise ValueError("config must be a mapping.")
        config = dict(config)
        if data.get("stage") in ("dynamic", "static"):
            config.setdefault("scenario", data["stage"])
        seed = data.get("seed", data.get("training_seed", 2026))
    else:
        config = dict(data)
        seed = config.pop("seed", 2026)
    if "stage" in config:
        config.setdefault("scenario", config.pop("stage"))
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("Seed must be a nonnegative integer.")
    if "grid_rows" in config or "dirt_dynamics" in config:
        raise ValueError("This file uses the earlier desktop model. Use a training config with grid_size and scenario.")
    return config, seed
