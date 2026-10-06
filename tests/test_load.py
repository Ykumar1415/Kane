"""Local-checkpoint tests for kane.load, with no network access."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("safetensors")


def write_tiny_checkpoint(directory: Path) -> None:
    """Create config.json and a small model.safetensors beneath *directory*."""
    config = {
        "name": "kane-smoke-text",
        "modality": "text",
        "d_model": 8,
        "n_blocks": 1,
        "n_heads": 2,
        "d_ff": 16,
        "window_size": 8,
        "max_context": 64,
        "vocab_size": 32,
        "max_levels": 3,
        "dropout": 0.0,
    }
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "config.json").write_text(
        json.dumps(config, indent=2) + "\n", encoding="utf-8"
    )

    try:
        import torch
        from safetensors.torch import save_file

        tensors = {
            "token_embed.weight": torch.zeros(32, 8),
            "window_pos_embed.weight": torch.zeros(8, 8),
        }
        save_file(tensors, str(directory / "model.safetensors"))
        return
    except ImportError:
        pass

    import numpy as np
    from safetensors.numpy import save_file as save_numpy

    numpy_tensors = {
        "token_embed.weight": np.zeros((32, 8), dtype=np.float32),
        "window_pos_embed.weight": np.zeros((8, 8), dtype=np.float32),
    }
    save_numpy(numpy_tensors, str(directory / "model.safetensors"))


def test_check_import_kane_does_not_pull_torch() -> None:
    """Keep ``import kane`` independent of torch unless the session already imported it."""
    for key in list(sys.modules):
        if key == "kane" or key.startswith("kane."):
            del sys.modules[key]

    # Check for torch only when this session did not already import it.
    torch_already = "torch" in sys.modules
    import kane

    assert kane.__version__ == "0.1.0"
    if not torch_already:
        assert "torch" not in sys.modules
        assert "kane.load" not in sys.modules
        assert "kane.client" not in sys.modules
    # Resolving the lazy attribute must not import torch for the load module.
    # The load module may import torch later, but only when reading weights with it.
    assert callable(getattr(kane, "load"))


def test_check_load_local_temp_checkpoint(tmp_path: Path) -> None:
    from kane.load import CheckpointBundle, load_checkpoint

    checkpoint_directory = tmp_path / "smoke-text"
    write_tiny_checkpoint(checkpoint_directory)

    loaded = load_checkpoint(checkpoint_directory, modality="text")
    assert isinstance(loaded, CheckpointBundle)
    assert loaded.config["name"] == "kane-smoke-text"
    assert loaded.config["d_model"] == 8
    assert set(loaded.state_dict.keys()) >= {
        "token_embed.weight",
        "window_pos_embed.weight",
    }
    assert loaded.modality == "text"
    assert loaded.path is not None


def test_check_load_resolves_modality_subdir(tmp_path: Path) -> None:
    from kane.load import load_checkpoint

    root = tmp_path / "repo"
    write_tiny_checkpoint(root / "text")
    vision_dir = root / "vision"
    vision_dir.mkdir(parents=True)
    (vision_dir / "config.json").write_text(
        json.dumps({"name": "should-not-load", "modality": "vision"}),
        encoding="utf-8",
    )

    loaded = load_checkpoint(root, modality="text")
    assert loaded.config["name"] == "kane-smoke-text"
    assert loaded.config["modality"] == "text"


def test_check_text_and_vision_configs_ship_with_the_package() -> None:
    from kane.train.yaml_config import configs_dir, read_run_config

    root = configs_dir()
    assert (root / "base.yaml").is_file()
    assert (root / "kane-text-1.0.0.yaml").is_file()
    assert (root / "kane-vision-1.0.0.yaml").is_file()
    text = read_run_config(root / "kane-text-1.0.0.yaml")
    vision_dir = read_run_config(root / "kane-vision-1.0.0.yaml")
    assert text["model"]["backbone"]["repo"]
    assert vision_dir["model"]["vision"]["repo"]
    assert text["model"]["modality"] == "text"
    assert vision_dir["model"]["modality"] == "vision"


def test_check_hub_import_error_message(monkeypatch: pytest.MonkeyPatch) -> None:
    """A missing huggingface_hub produces a clear ImportError that points to kane[hub]."""
    import builtins

    import kane.load as load_module

    original_import = builtins.__import__

    def fake_import(module_name: str, globals=None, locals=None, fromlist=(), level=0):
        if module_name == "huggingface_hub" or module_name.startswith("huggingface_hub."):
            raise ImportError("blocked for test")
        return original_import(module_name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(ImportError, match=r"kane\[hub\]|huggingface_hub"):
        load_module.download_checkpoint("org/does-not-matter", modality="text")
