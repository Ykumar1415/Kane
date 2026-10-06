"""Encoder block combining window attention, latent pooling, bank attention, and FFNs."""

from __future__ import annotations

import torch.nn as nn
from torch import Tensor

from .attention import PositionwiseFFN, BankAttention, WindowPool, WindowAttention


class WindowBlock(nn.Module):
    """Single encoder block operating on token windows and the latent bank."""

    def __init__(
        self,
        width: int,
        head_count: int,
        ff_width: int,
        window_span: int,
        drop_rate: float = 0.0,
    ) -> None:
        super().__init__()
        self.window_span = window_span
        self.window_attention = WindowAttention(width, head_count, window_span, drop_rate)
        self.window_pool = WindowPool(width, head_count, drop_rate)
        self.bank_attention = BankAttention(width, head_count, drop_rate)
        self.token_ffn = PositionwiseFFN(width, ff_width, drop_rate)
        self.bank_ffn = PositionwiseFFN(width, ff_width, drop_rate)
        # Project bank latents back into their windows as an additive residual.
        self.bank_to_tokens = nn.Linear(width, width)

    def forward(
        self,
        token_states: Tensor,
        valid_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Process token states and refine the latent bank.
        Args:
            token_states: [B, N, D]
            valid_mask: [B, N] True = valid
        Returns:
            Updated token_states [B, N, D] and bank_states [B, C, D]
        """
        batch_size, sequence_length, hidden_size = token_states.shape
        window_span = self.window_span
        window_count = sequence_length // window_span

        token_states = self.window_attention(token_states, valid_mask)
        bank_states = self.window_pool(token_states, window_span, valid_mask)

        bank_mask = None
        if valid_mask is not None:
            bank_mask = valid_mask.view(batch_size, window_count, window_span).any(dim=-1)

        bank_states = self.bank_attention(bank_states, bank_mask)
        bank_states = self.bank_ffn(bank_states)

        # Add the bank summary to every token in its corresponding window.
        bank_injection = self.bank_to_tokens(bank_states)  # Projected bank injection has shape [B, C, D].
        bank_injection = bank_injection.unsqueeze(2).expand(batch_size, window_count, window_span, hidden_size).reshape(batch_size, sequence_length, hidden_size)
        token_states = token_states + bank_injection
        token_states = self.token_ffn(token_states)
        return token_states, bank_states


class BankRefiner(nn.Module):
    """Refine only the latent bank for a few steps, without decoding tokens.

    Applied when the early head remains interior. Each step costs c² rather than n².
    """

    def __init__(self, width: int, head_count: int, ff_width: int, step_count: int) -> None:
        super().__init__()
        self.stages = nn.ModuleList(
            nn.ModuleList(
                [
                    BankAttention(width, head_count),
                    PositionwiseFFN(width, ff_width),
                ]
            )
            for _ in range(step_count)
        )

    def forward(self, bank_states: Tensor, bank_mask: Tensor | None = None) -> Tensor:
        for bank_layer, ffn_layer in self.stages:
            bank_states = bank_layer(bank_states, bank_mask)
            bank_states = ffn_layer(bank_states)
        return bank_states
