"""Load a Kane checkpoint from a local directory or a Hugging Face repo id.

Local layout (per modality directory)::

    config.json
    model.safetensors

Hugging Face repos that ship both modalities use sibling subdirectories
``text/`` and ``vision/``. ``load_checkpoint(..., modality=...)`` downloads
only that subtree via ``allow_patterns``, never the sibling modality.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Mapping

ModalityKind = Literal["text", "vision"]

WEIGHTS_FILENAME = "model.safetensors"
CONFIG_FILENAME = "config.json"


@dataclass
class CheckpointBundle:
    """Result returned by :func:`load_checkpoint`.

    Always exposes ``.config`` (parsed JSON) and ``.state_dict`` (tensor map).
    When ``torch`` is installed and the config looks like a :class:`TowerConfig`,
    ``.model`` may hold a constructed ``DecisionModel`` with weights applied.
    """

    config: dict[str, Any]
    state_dict: Mapping[str, Any]
    model: Any | None = field(default=None, repr=False)
    modality: ModalityKind = "text"
    path: str | None = None


def load_checkpoint(
    checkpoint_source: str | Path,
    *,
    modality: ModalityKind = "text",
) -> CheckpointBundle:
    """Load checkpoint config and weights for a single modality.

    Parameters
    ----------
    checkpoint_source:
        Local directory (an absolute or relative path that exists as a directory),
        or a Hugging Face hub repo id (e.g. ``org/kane-1.0.0``).
    modality:
        ``\"text\"`` or ``\"vision\"``. Hub downloads use ``allow_patterns`` so
        only this modality's files are fetched.
    """
    if modality not in ("text", "vision"):
        raise ValueError(f"modality must be 'text' or 'vision', got {modality!r}")

    source_path = Path(checkpoint_source)
    if source_path.is_dir():
        checkpoint_directory = find_checkpoint_dir(source_path, modality)
        return read_checkpoint_dir(checkpoint_directory, modality=modality)

    # A path that does not exist is treated as a Hugging Face repo id
    return download_checkpoint(str(checkpoint_source), modality=modality)


def find_checkpoint_dir(root: Path, modality: ModalityKind) -> Path:
    """Prefer ``root/<modality>/`` when present, otherwise ``root`` itself."""
    sub = root / modality
    if sub.is_dir() and (sub / CONFIG_FILENAME).is_file():
        return sub
    if (root / CONFIG_FILENAME).is_file():
        return root
    raise FileNotFoundError(
        f"No {CONFIG_FILENAME} under {root} or {sub}. "
        "Expected a modality directory with config.json + model.safetensors."
    )


def read_checkpoint_dir(checkpoint_directory: Path, *, modality: ModalityKind) -> CheckpointBundle:
    config_file = checkpoint_directory / CONFIG_FILENAME
    weights_file = checkpoint_directory / WEIGHTS_FILENAME
    if not config_file.is_file():
        raise FileNotFoundError(f"Missing {config_file}")
    if not weights_file.is_file():
        raise FileNotFoundError(f"Missing {weights_file}")

    with config_file.open(encoding="utf-8") as handle:
        metadata = json.load(handle)
    if not isinstance(metadata, dict):
        raise TypeError(f"{config_file} must contain a JSON object")

    weight_map = read_weight_file(weights_file)
    network = try_build_model(metadata, weight_map)
    return CheckpointBundle(
        config=metadata,
        state_dict=weight_map,
        model=network,
        modality=modality,
        path=str(checkpoint_directory.resolve()),
    )


def download_checkpoint(repo_id: str, *, modality: ModalityKind) -> CheckpointBundle:
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:  # pragma: no cover - exercised when hub missing
        raise ImportError(
            "Loading from a Hugging Face repo id requires huggingface_hub. "
            "Install with: pip install 'kane[hub]' or pip install huggingface_hub"
        ) from exc

    # Download only this modality's subtree, never the sibling (text vs vision).
    path_patterns = [f"{modality}/*", f"{modality}/**"]
    download_root = Path(
        snapshot_download(
            repo_id=repo_id,
            allow_patterns=path_patterns,
        )
    )
    checkpoint_directory = find_checkpoint_dir(download_root, modality)
    return read_checkpoint_dir(checkpoint_directory, modality=modality)


def read_weight_file(weights_file: Path) -> dict[str, Any]:
    try:
        import safetensors  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            "Reading model.safetensors requires the safetensors package. "
            "Install with: pip install safetensors (also in kane[hub])"
        ) from exc

    # Prefer torch tensors when torch is available, otherwise numpy arrays.
    try:
        import torch  # noqa: F401
        from safetensors.torch import load_file as load_torch_file

        return dict(load_torch_file(str(weights_file)))
    except ImportError:
        from safetensors.numpy import load_file as load_numpy_file

        return dict(load_numpy_file(str(weights_file)))


def try_build_model(
    metadata: Mapping[str, Any],
    weight_map: Mapping[str, Any],
) -> Any | None:
    """Optionally construct a DecisionModel when torch and a matching config are present."""
    try:
        import torch  # noqa: F401
        from kane.model.config import TowerConfig
        from kane.model.kane import DecisionModel
    except ImportError:
        return None

    # config.json keeps the published key names; map them to the
    # renamed dataclass fields.
    serialized_fields = {
        "d_model": "width",
        "n_blocks": "depth",
        "n_heads": "head_count",
        "d_ff": "ff_width",
        "window_size": "window_span",
        "max_context": "context_cap",
        "vocab_size": "vocab_entries",
        "max_levels": "level_cap",
        "dropout": "drop_rate",
        "name": "name",
    }
    model_kwargs = {
        field_name: metadata[key]
        for key, field_name in serialized_fields.items()
        if key in metadata
    }
    if "width" not in model_kwargs or "head_count" not in model_kwargs:
        return None
    try:
        tower_config = TowerConfig(**model_kwargs)
        network = DecisionModel(tower_config)
        network.load_state_dict(weight_map, strict=False)
        network.eval()
        return network
    except Exception:
        # Smoke or partial weight files still return the tensors plus config.
        return None


__all__ = ["CheckpointBundle", "load_checkpoint"]
