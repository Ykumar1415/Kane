"""Option-set head and primitive noul, choice, and score readouts."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .attention import MultiHeadAttn
from .confidence import temperature_for_count


class OptionEncoder(nn.Module):
    """Two-layer transformer over option sets, with **no** positional embeddings.

    Permuting the options permutes the outputs and nothing else.
    """

    def __init__(self, width: int, head_count: int, ff_width: int, drop_rate: float = 0.0) -> None:
        super().__init__()
        layer = nn.TransformerEncoderLayer(
            d_model=width,
            nhead=head_count,
            dim_feedforward=ff_width,
            dropout=drop_rate,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=2, enable_nested_tensor=False)
        self.logit_projection = nn.Linear(width, 1)

    def forward(self, option_vectors: Tensor, option_mask: Tensor | None = None) -> Tensor:
        """Encode an option set and produce one logit per option.
        Args:
            option_vectors: [B, K, D]
            option_mask: [B, K] True = valid option
        Returns:
            option_logits [B, K]
        """
        ignore_mask = None
        if option_mask is not None:
            # For nn.TransformerEncoder, True marks positions to ignore.
            ignore_mask = ~option_mask
        attended = self.encoder(option_vectors, src_key_padding_mask=ignore_mask)
        option_logits = self.logit_projection(attended).squeeze(-1)
        if option_mask is not None:
            # A large negative value keeps softmax finite on MPS, unlike -inf.
            option_logits = option_logits.masked_fill(~option_mask, -1.0e4)
        return option_logits


class OptionMemoryAttention(nn.Module):
    """Cross-attend option description vectors to the latent bank states."""

    def __init__(self, width: int, head_count: int, drop_rate: float = 0.0) -> None:
        super().__init__()
        self.attn = MultiHeadAttn(width, head_count, drop_rate)
        self.query_norm = nn.LayerNorm(width)
        self.memory_norm = nn.LayerNorm(width)

    def forward(
        self,
        option_inputs: Tensor,
        bank_states: Tensor,
        bank_mask: Tensor | None = None,
    ) -> Tensor:
        """Attend from option inputs to bank states.
        Args:
            option_inputs: [B, K, D]
            bank_states: [B, C, D]
            bank_mask: [B, C] True = valid latent
        Returns:
            Updated option vectors [B, K, D]
        """
        projected_query = self.query_norm(option_inputs)
        kv = self.memory_norm(bank_states)
        return option_inputs + self.attn(projected_query, kv, kv, valid_mask=bank_mask)


def corn_masses(conditional_probs: Tensor) -> Tensor:
    """Convert CORN ``conditional_probs`` [..., L-1] into level masses [..., L].

    conditional_probs[..., r] = P(Y > r | Y > r-1), with Y > -1 certain.
    Survival S_r = P(Y > r) = prod_{j=0}^{r} conditional_probs[..., j].
    """
    # Survival probabilities after each conditional have shape [..., L-1].
    log_conditionals = torch.log(conditional_probs.clamp(min=1e-8))
    log_survival = torch.cumsum(log_conditionals, dim=-1)
    survival = torch.exp(log_survival)  # Entries represent P(Y>0), P(Y>1), ..., P(Y>L-2).

    leading_one = torch.ones(*survival.shape[:-1], 1, device=conditional_probs.device, dtype=conditional_probs.dtype)
    trailing_zero = torch.zeros(*survival.shape[:-1], 1, device=conditional_probs.device, dtype=conditional_probs.dtype)
    # Bracket survival with P(Y > -1) = 1 and P(Y > L-1) = 0.
    extended_survival = torch.cat([leading_one, survival, trailing_zero], dim=-1)  # Extended survival has shape [..., L+1].
    level_masses = extended_survival[..., :-1] - extended_survival[..., 1:]  # Differencing adjacent survival values gives level masses [..., L].
    return level_masses.clamp(min=0.0)


class OrdinalHead(nn.Module):
    """CORN ordinal head with two mixture components.

    μ2 = μ1 + softplus(δ); q = α P1 + (1-α) P2.
    Here α weights the **lower** component.
    """

    def __init__(self, width: int, head_count: int, level_cap: int = 10) -> None:
        super().__init__()
        self.level_cap = level_cap
        self.query_projection = nn.Linear(width, width)
        self.cross = MultiHeadAttn(width, head_count)
        self.token_cross = MultiHeadAttn(width, head_count)
        self.gate = nn.Linear(width, 1)
        self.mu = nn.Linear(width, 1)
        self.delta = nn.Linear(width, 1)
        # Shared CORN base logits span [level_cap - 1] before the μ shift.
        self.corn_offsets = nn.Parameter(torch.zeros(level_cap - 1))
        self.corn_slopes = nn.Linear(width, level_cap - 1)

    def forward(
        self,
        query_vector: Tensor,
        bank_states: Tensor,
        level_count: int,
        bank_mask: Tensor | None = None,
        temp_scale: Tensor | float = 1.0,
        token_states: Tensor | None = None,
        token_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Score ordinal levels with two CORN mixture components.
        Args:
            query_vector: [B, D] or [B, Q, D]
            bank_states: [B, C, D]
            level_count: L in [2, level_cap]
            bank_mask: [B, C] True = valid latent
            temp_scale: Cardinality temperature T(type, L) applied to CORN
                logits before the sigmoid, matching softmax(z/T) for choice.
            token_states: Optional token states for an additional cross-attention.
            token_mask: [B, N] True = valid token
        Returns:
            level_masses [B, L] or [B, Q, L], and lower_gate [B] or [B, Q]
        """
        collapse_query = False
        if query_vector.dim() == 2:
            query_vector = query_vector.unsqueeze(1)
            collapse_query = True
        batch_size, question_count, hidden_size = query_vector.shape
        projected_query = self.query_projection(query_vector)  # Projected queries have shape [B, Q, D].
        # Cross-attend every question query to the bank latents.
        flat_queries = projected_query.reshape(batch_size * question_count, 1, hidden_size)
        expanded_bank = bank_states.unsqueeze(1).expand(batch_size, question_count, bank_states.size(1), hidden_size).reshape(batch_size * question_count, bank_states.size(1), hidden_size)
        expanded_bank_mask = None
        if bank_mask is not None:
            expanded_bank_mask = bank_mask.unsqueeze(1).expand(batch_size, question_count, -1).reshape(batch_size * question_count, -1)
        attended = self.cross(flat_queries, expanded_bank, expanded_bank, valid_mask=expanded_bank_mask).squeeze(1)  # Attended queries have shape [B*Q, D].
        attended = attended.view(batch_size, question_count, hidden_size)
        if token_states is not None:
            flat_attended = attended.reshape(batch_size * question_count, 1, hidden_size)
            expanded_tokens = token_states.unsqueeze(1).expand(batch_size, question_count, token_states.size(1), hidden_size).reshape(
                batch_size * question_count, token_states.size(1), hidden_size
            )
            expanded_token_mask = None
            if token_mask is not None:
                expanded_token_mask = token_mask.unsqueeze(1).expand(batch_size, question_count, -1).reshape(batch_size * question_count, -1)
            attended = attended + self.token_cross(flat_attended, expanded_tokens, expanded_tokens, valid_mask=expanded_token_mask).view(batch_size, question_count, hidden_size)

        lower_gate = torch.sigmoid(self.gate(attended)).squeeze(-1)  # Lower-component gate has shape [B, Q].
        lower_location = self.mu(attended).squeeze(-1)
        upper_location = lower_location + F.softplus(self.delta(attended).squeeze(-1))
        slopes = self.corn_slopes(attended)[..., : level_count - 1]  # Slopes have shape [B, Q, L-1].
        offsets = self.corn_offsets[: level_count - 1]

        if isinstance(temp_scale, Tensor):
            temperature_value = temp_scale.clamp(min=1e-4)
            while temperature_value.dim() < 1:
                temperature_value = temperature_value.view(1)
        else:
            temperature_value = max(float(temp_scale), 1e-4)

        def component_masses(mu: Tensor) -> Tensor:
            # Larger μ shifts mass to higher levels, so ADD μ to the CORN
            # logits before dividing by T. Subtracting μ would move mass down,
            # making μ2=μ1+softplus(δ) the lower pole and α (on μ1) the weight
            # of the higher component. The plus sign keeps μ2 higher and makes
            # α weight the lower component (μ1), as in docs/architecture.md.
            option_logits = (offsets + slopes + mu.unsqueeze(-1)) / temperature_value
            conditional_probs = torch.sigmoid(option_logits)
            return corn_masses(conditional_probs)

        lower_masses = component_masses(lower_location)
        upper_masses = component_masses(upper_location)
        # Weight the lower component (μ1) by α and the higher (μ2) by 1-α.
        level_masses = lower_gate.unsqueeze(-1) * lower_masses + (1.0 - lower_gate.unsqueeze(-1)) * upper_masses
        level_masses = level_masses / level_masses.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        if collapse_query:
            return level_masses.squeeze(1), lower_gate.squeeze(1)
        return level_masses, lower_gate


class BinaryHead(nn.Module):
    """Produce a binary yes/no probability with sigmoid after latent cross-attention."""

    def __init__(self, width: int, head_count: int) -> None:
        super().__init__()
        self.query_projection = nn.Linear(width, width)
        self.cross = MultiHeadAttn(width, head_count)
        self.token_cross = MultiHeadAttn(width, head_count)
        self.out = nn.Linear(width, 1)

    def forward(
        self,
        query_vector: Tensor,
        bank_states: Tensor,
        bank_mask: Tensor | None = None,
        token_states: Tensor | None = None,
        token_mask: Tensor | None = None,
    ) -> Tensor:
        """Predict p(yes) from queries and latent bank states.
        Args:
            query_vector: [B, Q, D]
            bank_states: [B, C, D]
            bank_mask: [B, C] True = valid latent
            token_states: Optional token states for extra cross-attention
            token_mask: [B, N] True = valid token
        Returns:
            p(yes) [B, Q]
        """
        batch_size, question_count, hidden_size = query_vector.shape
        projected_query = self.query_projection(query_vector)
        flat_queries = projected_query.reshape(batch_size * question_count, 1, hidden_size)
        expanded_bank = bank_states.unsqueeze(1).expand(batch_size, question_count, bank_states.size(1), hidden_size).reshape(batch_size * question_count, bank_states.size(1), hidden_size)
        expanded_bank_mask = None
        if bank_mask is not None:
            expanded_bank_mask = bank_mask.unsqueeze(1).expand(batch_size, question_count, -1).reshape(batch_size * question_count, -1)
        attended = self.cross(flat_queries, expanded_bank, expanded_bank, valid_mask=expanded_bank_mask).squeeze(1)
        attended = attended.view(batch_size, question_count, hidden_size)
        if token_states is not None:
            flat_attended = attended.reshape(batch_size * question_count, 1, hidden_size)
            expanded_tokens = token_states.unsqueeze(1).expand(batch_size, question_count, token_states.size(1), hidden_size).reshape(
                batch_size * question_count, token_states.size(1), hidden_size
            )
            expanded_token_mask = None
            if token_mask is not None:
                expanded_token_mask = token_mask.unsqueeze(1).expand(batch_size, question_count, -1).reshape(batch_size * question_count, -1)
            attended = attended + self.token_cross(flat_attended, expanded_tokens, expanded_tokens, valid_mask=expanded_token_mask).view(batch_size, question_count, hidden_size)
        return torch.sigmoid(self.out(attended).squeeze(-1))


class SetChoiceHead(nn.Module):
    """Choose among options by latent cross-attention, set encoding, and softmax / T."""

    def __init__(self, width: int, head_count: int, ff_width: int, drop_rate: float = 0.0) -> None:
        super().__init__()
        self.cross = OptionMemoryAttention(width, head_count, drop_rate)
        self.token_cross = OptionMemoryAttention(width, head_count, drop_rate)
        self.set_encoder = OptionEncoder(width, head_count, ff_width, drop_rate)

    def forward(
        self,
        option_inputs: Tensor,
        bank_states: Tensor,
        option_mask: Tensor | None = None,
        bank_mask: Tensor | None = None,
        temp_scale: Tensor | float = 1.0,
        token_states: Tensor | None = None,
        token_mask: Tensor | None = None,
    ) -> Tensor:
        """Compute a probability simplex over the option set.
        Args:
            option_inputs: [B, K, D]
            bank_states: [B, C, D]
            option_mask: [B, K] True = valid option
            bank_mask: [B, C] True = valid latent
            temp_scale: Scalar or [B] cardinality temperature
            token_states: Optional token states for extra cross-attention
            token_mask: [B, N] True = valid token
        Returns:
            Probability simplex [B, K]
        """
        option_states = self.cross(option_inputs, bank_states, bank_mask)
        if token_states is not None:
            option_states = option_states + self.token_cross(option_states, token_states, token_mask)
        option_logits = self.set_encoder(option_states, option_mask)
        if isinstance(temp_scale, Tensor):
            while temp_scale.dim() < option_logits.dim():
                temp_scale = temp_scale.unsqueeze(-1)
            option_logits = option_logits / temp_scale.clamp(min=1e-4)
        else:
            option_logits = option_logits / max(float(temp_scale), 1e-4)
        return F.softmax(option_logits, dim=-1)


class DecisionHeads(nn.Module):
    """Bundle the noul, choice, and score heads with their temperature parameters."""

    def __init__(
        self,
        width: int,
        head_count: int,
        ff_width: int,
        level_cap: int = 10,
        drop_rate: float = 0.0,
        choice_temp_a: float = 0.0,
        choice_temp_b: float = 0.0,
        score_temp_a: float = 0.0,
        score_temp_b: float = 0.0,
    ) -> None:
        super().__init__()
        self.noul = BinaryHead(width, head_count)
        self.choice = SetChoiceHead(width, head_count, ff_width, drop_rate)
        self.score = OrdinalHead(width, head_count, level_cap)
        self.choice_temp_a = nn.Parameter(torch.tensor(float(choice_temp_a)))
        self.choice_temp_b = nn.Parameter(torch.tensor(float(choice_temp_b)))
        self.score_temp_a = nn.Parameter(torch.tensor(float(score_temp_a)))
        self.score_temp_b = nn.Parameter(torch.tensor(float(score_temp_b)))
        # Learned fallback queries used when the caller omits question embeddings.
        self.fallback_binary_query = nn.Parameter(torch.randn(1, width) * 0.02)
        self.fallback_ordinal_query = nn.Parameter(torch.randn(1, width) * 0.02)

    def choice_temperature(self, count: int | Tensor) -> Tensor:
        return temperature_for_count(self.choice_temp_a, self.choice_temp_b, count)

    def score_temperature(self, count: int | Tensor) -> Tensor:
        return temperature_for_count(self.score_temp_a, self.score_temp_b, count)
