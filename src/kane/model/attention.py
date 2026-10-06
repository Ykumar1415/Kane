"""Attention over fixed-size token windows and the latent bank."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class MultiHeadAttn(nn.Module):
    """Multi-head attention shared by window, bank, and cross-attention paths."""

    def __init__(self, width: int, head_count: int, drop_rate: float = 0.0) -> None:
        super().__init__()
        if width % head_count != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.head_count = head_count
        self.head_width = width // head_count
        self.query_projection = nn.Linear(width, width)
        self.key_projection = nn.Linear(width, width)
        self.value_projection = nn.Linear(width, width)
        self.output_projection = nn.Linear(width, width)
        self.drop_rate = nn.Dropout(drop_rate)

    def forward(
        self,
        query_states: Tensor,
        key_states: Tensor,
        value_states: Tensor,
        valid_mask: Tensor | None = None,
    ) -> Tensor:
        """Apply attention from query states to key/value states.
        Args:
            query_states: [B, Tq, D]
            key_states: [B, Tk, D]
            value_states: [B, Tk, D]
            valid_mask: [B, Tk] True = valid (attend), False = pad
        """
        batch_size, query_len, _ = query_states.shape
        key_len = key_states.size(1)
        queries = self.query_projection(query_states).view(batch_size, query_len, self.head_count, self.head_width).transpose(1, 2)
        keys = self.key_projection(key_states).view(batch_size, key_len, self.head_count, self.head_width).transpose(1, 2)
        values = self.value_projection(value_states).view(batch_size, key_len, self.head_count, self.head_width).transpose(1, 2)

        scale_factor = 1.0 / math.sqrt(self.head_width)
        attention_scores = torch.matmul(queries, keys.transpose(-2, -1)) * scale_factor  # Scores have shape [B, H, Tq, Tk].
        if valid_mask is not None:
            # Broadcast valid_mask from [B, Tk] to [B, 1, 1, Tk].
            attention_scores = attention_scores.masked_fill(~valid_mask[:, None, None, :], float("-inf"))
        attention_weights = F.softmax(attention_scores, dim=-1)
        attention_weights = torch.nan_to_num(attention_weights, nan=0.0)
        attention_weights = self.drop_rate(attention_weights)
        attention_output = torch.matmul(attention_weights, values)  # Per-head outputs have shape [B, H, Tq, Hd].
        attention_output = attention_output.transpose(1, 2).contiguous().view(batch_size, query_len, -1)
        return self.output_projection(attention_output)


class WindowAttention(nn.Module):
    """Apply full self-attention within each non-overlapping ``window_span`` window."""

    def __init__(
        self,
        width: int,
        head_count: int,
        window_span: int,
        drop_rate: float = 0.0,
    ) -> None:
        super().__init__()
        self.window_span = window_span
        self.attention_scores = MultiHeadAttn(width, head_count, drop_rate)
        self.norm = nn.LayerNorm(width)

    def forward(self, input_states: Tensor, valid_mask: Tensor | None = None) -> Tensor:
        """Attend within each window of ``window_span`` tokens.
        Args:
            input_states: [B, N, D], where N is divisible by ``window_span``
            valid_mask: [B, N] True = valid token
        """
        batch_size, N, D = input_states.shape
        window_span = self.window_span
        if N % window_span != 0:
            raise ValueError(f"sequence length {N} must be multiple of window_size {window_span}")
        window_count = N // window_span
        residual_states = input_states
        input_states = self.norm(input_states)
        # Flatten [B, C, W, D] windows to [B*C, W, D].
        windowed_states = input_states.view(batch_size, window_count, window_span, D).reshape(batch_size * window_count, window_span, D)
        window_mask = None
        if valid_mask is not None:
            window_mask = valid_mask.view(batch_size, window_count, window_span).reshape(batch_size * window_count, window_span)
        attention_output = self.attention_scores(windowed_states, windowed_states, windowed_states, valid_mask=window_mask)
        attention_output = attention_output.view(batch_size, window_count, window_span, D).reshape(batch_size, N, D)
        return residual_states + attention_output


class WindowPool(nn.Module):
    """Pool each window to one latent using a learned attention query."""

    def __init__(self, width: int, head_count: int, drop_rate: float = 0.0) -> None:
        super().__init__()
        self.query_states = nn.Parameter(torch.randn(1, 1, width) * 0.02)
        self.attention_scores = MultiHeadAttn(width, head_count, drop_rate)
        self.norm = nn.LayerNorm(width)

    def forward(self, input_states: Tensor, window_span: int, valid_mask: Tensor | None = None) -> Tensor:
        """Pool each ``window_span`` window into one latent.
        Args:
            input_states: [B, N, D]
            window_span: Number of tokens per window
            valid_mask: [B, N] True = valid token
        Returns:
            Pooled latents [B, C, D]
        """
        batch_size, N, D = input_states.shape
        window_span = window_span
        window_count = N // window_span
        input_states = self.norm(input_states)
        windowed_states = input_states.view(batch_size, window_count, window_span, D).reshape(batch_size * window_count, window_span, D)
        queries = self.query_states.expand(batch_size * window_count, 1, D)
        window_mask = None
        if valid_mask is not None:
            window_mask = valid_mask.view(batch_size, window_count, window_span).reshape(batch_size * window_count, window_span)
        pooled_latents = self.attention_scores(queries, windowed_states, windowed_states, valid_mask=window_mask)  # Pooled output has shape [B*C, 1, D].
        return pooled_latents.view(batch_size, window_count, D)


class BankAttention(nn.Module):
    """Apply full self-attention across all latent bank entries."""

    def __init__(self, width: int, head_count: int, drop_rate: float = 0.0) -> None:
        super().__init__()
        self.attention_scores = MultiHeadAttn(width, head_count, drop_rate)
        self.norm = nn.LayerNorm(width)

    def forward(self, bank_states: Tensor, bank_mask: Tensor | None = None) -> Tensor:
        """Refine bank states with full self-attention.
        Args:
            bank_states: [B, C, D]
            bank_mask: [B, C] True = window has at least one real token
        """
        residual_states = bank_states
        normalized_states = self.norm(bank_states)
        attention_output = self.attention_scores(normalized_states, normalized_states, normalized_states, valid_mask=bank_mask)
        return residual_states + attention_output


class PositionwiseFFN(nn.Module):
    def __init__(self, width: int, ff_width: int, drop_rate: float = 0.0) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, ff_width),
            nn.GELU(),
            nn.Dropout(drop_rate),
            nn.Linear(ff_width, width),
            nn.Dropout(drop_rate),
        )

    def forward(self, input_states: Tensor) -> Tensor:
        return input_states + self.layers(input_states)
