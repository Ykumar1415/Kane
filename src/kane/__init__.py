"""Kane: a decision model. One state in, typed questions (noul, choice, score),
a single forward pass, probabilities out. No text generation.
"""

from __future__ import annotations

__version__ = "0.1.0"

# Client and load are lazy-imported so that ``import kane`` never pulls in
# httpx / torch / safetensors / huggingface_hub / serve.
def __getattr__(name: str):
    if name == "Client":
        from kane.client import KaneClient

        return KaneClient
    if name == "load":
        from kane.load import load_checkpoint

        return load_checkpoint
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["Client", "load", "__version__"]
