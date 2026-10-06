"""Load a run YAML file that extends base.yaml from this package."""

from __future__ import annotations

from importlib import resources
from pathlib import Path
from typing import Any


def module_dir() -> Path:
    return Path(__file__).resolve().parent


def configs_dir() -> Path:
    return module_dir() / "configs"


def merge_nested_dicts(base_config: dict[str, Any], override_config: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base_config)
    for config_key, config_value in override_config.items():
        if config_key == "extends":
            continue
        if isinstance(config_value, dict) and isinstance(merged.get(config_key), dict):
            merged[config_key] = merge_nested_dicts(merged[config_key], config_value)
        else:
            merged[config_key] = config_value
    return merged


def read_run_config(config_path: str | Path | None = None) -> dict[str, Any]:
    try:
        import yaml
    except ImportError as exc:
        raise ImportError("PyYAML is required. Install the train extra.") from exc

    if config_path is None:
        config_path = configs_dir() / "kane-text-1.0.0.yaml"
    config_path = Path(config_path)
    if not config_path.is_file():
        candidate = configs_dir() / config_path.config_name
        if candidate.is_file():
            config_path = candidate
    with open(config_path, encoding="utf-8") as stream:
        run_config = yaml.safe_load(stream) or {}
    if not isinstance(run_config, dict):
        raise ValueError(f"config root must be a mapping: {config_path}")
    if "extends" in run_config:
        parent_name = str(run_config["extends"])
        if not parent_name.endswith((".yaml", ".yml")):
            parent_name = f"{parent_name}.yaml"
        parent_path = config_path.parent / parent_name
        if not parent_path.is_file():
            parent_path = configs_dir() / parent_name
        base_config = read_run_config(parent_path)
        run_config = merge_nested_dicts(base_config, run_config)
    return run_config


def resolve_profile(run_config: dict[str, Any]) -> dict[str, Any]:
    """Return the dimensions for the selected profile, plus name, backbone, and vision fields."""
    model_section = dict(run_config.get("model") or {})
    profile_name = str(model_section.get("profile", "dev"))
    profile_block = dict(model_section.get(profile_name) or {})
    for config_key in (
        "window_size",
        "max_context",
        "max_levels",
        "dropout",
        "tau_choice",
        "tau_score",
        "name",
        "vision_proj_dim",
        "n_refine",
        "backbone_dim",
    ):
        if config_key in model_section and config_key not in profile_block:
            profile_block[config_key] = model_section[config_key]
    vision_section = model_section.get("vision") or {}
    if profile_block.get("vision_proj_dim") is None and vision_section.get("proj_dim") is not None:
        profile_block["vision_proj_dim"] = vision_section["proj_dim"]
    profile_block["profile"] = profile_name
    profile_block["backbone"] = model_section.get("backbone")
    profile_block["modality"] = model_section.get("modality", "text")
    return profile_block


def checkpoint_path(run_config: dict[str, Any]) -> Path:
    raw_path = Path(str((run_config.get("checkpoint") or {}).get("dir", "checkpoints/default")))
    if raw_path.is_absolute():
        return raw_path
    return module_dir() / raw_path


def packaged_config(config_name: str) -> Path:
    """Return the path to a YAML file shipped inside the package."""
    config_path = configs_dir() / config_name
    if config_path.is_file():
        return config_path
    root = resources.files("kane.train") / "configs" / config_name
    return Path(str(root))
