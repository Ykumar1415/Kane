"""Configuration objects for the Kane network, without weights."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class TowerConfig:
    """Hyperparameters defining the architecture of a Kane text tower.

    ``FULL_TEXT_ARCH`` is a design target only; tests must not instantiate
    ``DecisionModel(FULL_TEXT_ARCH)`` because it is too large for CPU smoke runs.
    """

    width: int = 32
    depth: int = 2
    head_count: int = 4
    ff_width: int | None = None
    window_span: int = 128
    context_cap: int = 32768
    vocab_entries: int = 256
    level_cap: int = 10
    drop_rate: float = 0.0
    # Cardinality temperature parameters for T(type, k) = softplus(a + b log k).
    choice_temp_a: float = 0.0
    choice_temp_b: float = 0.0
    score_temp_a: float = 0.0
    score_temp_b: float = 0.0
    # Early-exit thresholds τ(type, k); smoke runs use one scalar for every k.
    choice_tau: float = 0.9
    score_tau: float = 0.9
    # Score-loss coefficients, stored here for convenience and reuse by training.
    rps_beta: float = 1.0
    entropy_gamma: float = 0.01
    # Width of the optional vision projection stub, used only with vision tokens.
    vision_width: int | None = None
    # Number of latent-bank refinement steps on the uncertain path; 0 disables them.
    refine_steps: int = 2
    # Hidden size of the frozen encoder; None selects learned embeddings for token ids.
    encoder_width: int | None = None
    name: str = "kane"

    def __post_init__(self) -> None:
        if self.ff_width is None:
            self.ff_width = 4 * self.width
        if self.width % self.head_count != 0:
            raise ValueError(
                f"width ({self.width}) must be divisible by head_count ({self.head_count})"
            )
        if self.window_span < 1:
            raise ValueError("window_span must be >= 1")
        if self.depth < 1:
            raise ValueError("depth must be >= 1")

    def parameter_estimate(self) -> int:
        """Estimate text-tower parameters across embeddings, blocks, and heads.

        Small bias terms are ignored. This is useful for documenting the scale
        of ``FULL_TEXT_ARCH``.
        """
        hidden = self.width
        ff_width = self.ff_width if self.ff_width is not None else 4 * hidden
        # Include token embeddings (the tied copy is unused) and within-window positions.
        embedding_params = self.vocab_entries * hidden + self.window_span * hidden
        # Per block, count the main matrices: window attention (4 d^2), latent
        # cross-attention (2 d^2), bank attention (4 d^2), and FFN (2 d ff).
        # The latent query (d) and norms (~2d) are comparatively small.
        params_per_block = (4 + 2 + 4) * hidden * hidden + 2 * hidden * ff_width
        block_params = self.depth * params_per_block
        # Option set: two encoder layers at about 2 * (4d^2 + 2 d ff), followed
        # by the noul, choice, and score heads.
        option_params = 2 * (4 * hidden * hidden + 2 * hidden * ff_width)
        head_params = hidden * 1 + hidden * hidden + (2 * (self.level_cap - 1) + 3) * hidden
        vision_params = 0
        if self.vision_width is not None:
            vision_params = self.vision_width * hidden
        return embedding_params + block_params + option_params + head_params + vision_params


# Compact randomly initialized configuration for tests and development training.
DEV_ARCH = TowerConfig(
    width=32,
    depth=2,
    head_count=4,
    ff_width=64,
    window_span=128,
    context_cap=32768,
    vocab_entries=128,
    level_cap=5,
    drop_rate=0.0,
    choice_tau=0.95,
    score_tau=0.95,
    name="kane-dev",
)


# Design target for an approximately 1B-parameter text tower. This is only a
# configuration object; tests must not materialize it.
#
# Parameter estimate from parameter_estimate:
#   d=1536, L=28, ff=6144, V=128000, w=128
#   embeddings ≈ V*d + w*d ≈ 197M
#   blocks ≈ 28 * (10*d^2 + 2*d*ff) ≈ 28 * (23.6M + 18.9M) ≈ 1.19B
#   heads and option set ≈ tens of M
#   total ≈ 1.4B (an order-of-magnitude target around 1B–1.5B; production
#   starts from a published multilingual encoder near 1B, not from scratch).
FULL_TEXT_ARCH = TowerConfig(
    width=1536,
    depth=28,
    head_count=24,
    ff_width=6144,
    window_span=128,
    context_cap=32768,
    vocab_entries=128_000,
    level_cap=10,
    drop_rate=0.0,
    vision_width=None,
    name="kane-1.0.0-text",
)


__all__ = ["TowerConfig", "DEV_ARCH", "FULL_TEXT_ARCH"]
