"""Kane decision model with a windowed text tower and option-set heads."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
from torch import Tensor

from .blocks import BankRefiner, WindowBlock
from .confidence import certainty
from .config import TowerConfig
from .heads import DecisionHeads


class ContextOverflowError(ValueError):
    """Raised when the tokenized state exceeds ``context_cap`` and is refused rather than cropped."""


@dataclass
class DecisionOutput:
    """Outputs from a forward pass over a batch of typed questions."""

    noul: Tensor | None = None  # Yes probabilities with shape [B, Qn].
    choice: Tensor | None = None  # Choice simplex with shape [B, Qc, K].
    score: Tensor | None = None  # Score simplex with shape [B, Qs, L].
    lower_gate: Tensor | None = None  # Lower-component gate with shape [B, Qs].
    exit_flags: Tensor | None = None  # Boolean exit flags with shape [B].
    choice_certainty: Tensor | None = None  # Choice confidence with shape [B, Qc].
    score_certainty: Tensor | None = None  # Score confidence with shape [B, Qs].
    bank_states: Tensor | None = None  # Final or early bank states with shape [B, C, D].
    blocks_executed: int = 0

    def as_dict(self) -> dict[str, Any]:
        return {
            "noul": self.noul,
            "choice": self.choice,
            "score": self.score,
            "alpha": self.lower_gate,
            "early_exit": self.exit_flags,
            "choice_confidence": self.choice_certainty,
            "score_confidence": self.score_certainty,
            "latents": self.bank_states,
            "blocks_run": self.blocks_executed,
        }


class PatchProjection(nn.Module):
    """Optionally project frozen vision patch vectors into the token stream."""

    def __init__(self, in_dim: int, width: int) -> None:
        super().__init__()
        self.proj = nn.Linear(in_dim, width)

    def forward(self, patches: Tensor) -> Tensor:
        return self.proj(patches)


class DecisionModel(nn.Module):
    """Decision model built on a text tower with an optional vision projection.

    The router is **not** part of this network; routing belongs to serve.
    """

    def __init__(self, config: TowerConfig) -> None:
        super().__init__()
        self.config = config
        hidden_size = config.width
        self.token_embeddings = nn.Embedding(config.vocab_entries, hidden_size)
        # Position ids stay **within each window** (0..window_span-1); there are no global positions.
        self.window_positions = nn.Embedding(config.window_span, hidden_size)
        self.blocks = nn.ModuleList(
            [
                WindowBlock(
                    width=hidden_size,
                    head_count=config.head_count,
                    ff_width=config.ff_width or 4 * hidden_size,
                    window_span=config.window_span,
                    drop_rate=config.drop_rate,
                )
                for _ in range(config.depth)
            ]
        )
        self.output_norm = nn.LayerNorm(hidden_size)
        self.decision_heads = DecisionHeads(
            width=hidden_size,
            head_count=config.head_count,
            ff_width=config.ff_width or 4 * hidden_size,
            level_cap=config.level_cap,
            drop_rate=config.drop_rate,
            choice_temp_a=config.choice_temp_a,
            choice_temp_b=config.choice_temp_b,
            score_temp_a=config.score_temp_a,
            score_temp_b=config.score_temp_b,
        )
        # Use the same architecture for the cheap early-exit head, with separate weights.
        self.early_decision_heads = DecisionHeads(
            width=hidden_size,
            head_count=config.head_count,
            ff_width=config.ff_width or 4 * hidden_size,
            level_cap=config.level_cap,
            drop_rate=config.drop_rate,
            choice_temp_a=config.choice_temp_a,
            choice_temp_b=config.choice_temp_b,
            score_temp_a=config.score_temp_a,
            score_temp_b=config.score_temp_b,
        )
        self.bank_refiner = (
            BankRefiner(hidden_size, config.head_count, config.ff_width or 4 * hidden_size, config.refine_steps)
            if config.refine_steps > 0
            else None
        )
        self.encoder_projection = (
            nn.Linear(config.encoder_width, hidden_size) if config.encoder_width not in (None, hidden_size) else None
        )
        self.patch_projection: PatchProjection | None = None
        if config.vision_width is not None:
            self.patch_projection = PatchProjection(config.vision_width, hidden_size)

        self.choice_tau = config.choice_tau
        self.score_tau = config.score_tau

    def _enforce_context_limit(self, length: int) -> None:
        if length > self.config.context_cap:
            raise ContextOverflowError(
                f"context length {length} exceeds max_context={self.config.context_cap}; "
                "refusing (not cropping)"
            )

    def _pad_to_window_multiple(
        self,
        token_ids: Tensor,
        token_mask: Tensor | None,
    ) -> tuple[Tensor, Tensor]:
        """Pad the sequence length to a multiple of ``window_span``."""
        batch_size, length = token_ids.shape
        self._enforce_context_limit(length)
        window_span = self.config.window_span
        padding = (window_span - (length % window_span)) % window_span
        if padding:
            token_ids = nn.functional.pad(token_ids, (0, padding), value=0)
            if token_mask is None:
                token_mask = torch.ones(batch_size, length, device=token_ids.device, dtype=torch.bool)
                token_mask = nn.functional.pad(token_mask, (0, padding), value=False)
            else:
                token_mask = nn.functional.pad(
                    token_mask.bool(), (0, padding), value=False
                )
        else:
            if token_mask is None:
                token_mask = torch.ones(batch_size, length, device=token_ids.device, dtype=torch.bool)
            else:
                token_mask = token_mask.bool()
        return token_ids, token_mask

    def embed_tokens(
        self,
        token_ids: Tensor,
        token_mask: Tensor | None = None,
        image_patches: Tensor | None = None,
        encoder_states: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Embed tokens and pad them into windows.

        Returns ``(token_states [B,N,D], valid_mask [B,N])``. When
        ``encoder_states`` supplies a frozen encoder's hidden states,
        token-to-token attention remains windowed and the learned
        ``token_embeddings`` are unused.
        """
        if encoder_states is not None:
            if encoder_states.size(1) > self.config.context_cap:
                self._enforce_context_limit(encoder_states.size(1))
            token_states = encoder_states
            if self.encoder_projection is not None:
                token_states = self.encoder_projection(token_states)
            batch_size, length, _ = token_states.shape
            window_span = self.config.window_span
            if token_mask is None:
                valid_mask = torch.ones(batch_size, length, device=token_states.device, dtype=torch.bool)
            else:
                valid_mask = token_mask.to(dtype=torch.bool)
            padding = (window_span - (length % window_span)) % window_span
            if padding:
                token_states = nn.functional.pad(token_states, (0, 0, 0, padding))
                valid_mask = nn.functional.pad(valid_mask, (0, padding), value=False)
            position_ids = torch.arange(window_span, device=token_states.device).repeat(token_states.size(1) // window_span)
            token_states = token_states + self.window_positions(position_ids)[None, :, :]
            return token_states, valid_mask

        token_ids, valid_mask = self._pad_to_window_multiple(token_ids, token_mask)
        batch_size, length = token_ids.shape
        window_span = self.config.window_span
        token_states = self.token_embeddings(token_ids)
        # Use within-window positions only, with no global or absolute sequence positions.
        position_ids = torch.arange(window_span, device=token_ids.device).repeat(length // window_span)
        token_states = token_states + self.window_positions(position_ids)[None, :, :]

        if image_patches is not None:
            if self.patch_projection is None:
                raise ValueError("vision_patches provided but vision_proj_dim is not configured")
            # Prepend projected patches; the total length still counts toward context_cap.
            projected_patches = self.patch_projection(image_patches)  # Projected patches have shape [B, P, D].
            patch_count = projected_patches.size(1)
            self._enforce_context_limit(length + patch_count)
            token_states = torch.cat([projected_patches, token_states], dim=1)
            patch_mask = torch.ones(batch_size, patch_count, device=token_states.device, dtype=torch.bool)
            valid_mask = torch.cat([patch_mask, valid_mask], dim=1)
            # Restore a whole-window length after prepending the patches.
            padded_length = token_states.size(1)
            padding = (window_span - (padded_length % window_span)) % window_span
            if padding:
                token_states = nn.functional.pad(token_states, (0, 0, 0, padding))
                valid_mask = nn.functional.pad(valid_mask, (0, padding), value=False)
        return token_states, valid_mask

    def encode(
        self,
        token_ids: Tensor,
        token_mask: Tensor | None = None,
        image_patches: Tensor | None = None,
        depth: int | None = None,
        encoder_states: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Run the configured encoder blocks.

        Returns:
            token_states, bank_states, valid_mask
        """
        token_states, valid_mask = self.embed_tokens(
            token_ids, token_mask, image_patches, encoder_states=encoder_states
        )
        blocks_to_run = self.config.depth if depth is None else depth
        bank_states = None
        for block_index in range(blocks_to_run):
            token_states, bank_states = self.blocks[block_index](token_states, valid_mask)
        assert bank_states is not None
        token_states = self.output_norm(token_states)
        return token_states, bank_states, valid_mask

    def _bank_validity(self, valid_mask: Tensor) -> Tensor:
        batch_size, length = valid_mask.shape
        window_span = self.config.window_span
        return valid_mask.view(batch_size, length // window_span, window_span).any(dim=-1)

    def _apply_heads(
        self,
        decision_heads: DecisionHeads,
        bank_states: Tensor,
        bank_mask: Tensor,
        *,
        binary_queries: Tensor | None,
        option_vectors: Tensor | None,
        option_mask: Tensor | None,
        ordinal_queries: Tensor | None,
        level_counts: int | None,
        token_states: Tensor | None = None,
        token_mask: Tensor | None = None,
    ) -> dict[str, Tensor | None]:
        out: dict[str, Tensor | None] = {
            "noul": None,
            "choice": None,
            "score": None,
            "alpha": None,
            "choice_confidence": None,
            "score_confidence": None,
        }
        batch_size = bank_states.size(0)

        if binary_queries is not None:
            if binary_queries.dim() == 2:
                binary_queries = binary_queries.unsqueeze(0).expand(batch_size, -1, -1)
            out["noul"] = decision_heads.noul(
                binary_queries, bank_states, bank_mask, token_states=token_states, token_mask=token_mask
            )

        if option_vectors is not None:
            # option_vectors has shape [B, Qc, K, D] or [B, K, D].
            if option_vectors.dim() == 3:
                option_vectors = option_vectors.unsqueeze(1)
            batch_size, choice_count, option_count, hidden_size = option_vectors.shape
            flat_options = option_vectors.reshape(batch_size * choice_count, option_count, hidden_size)
            flat_option_mask = None
            if option_mask is not None:
                if option_mask.dim() == 2:
                    option_mask = option_mask.unsqueeze(1)
                flat_option_mask = option_mask.reshape(batch_size * choice_count, option_count)
            expanded_bank = bank_states.unsqueeze(1).expand(batch_size, choice_count, bank_states.size(1), hidden_size).reshape(
                batch_size * choice_count, bank_states.size(1), hidden_size
            )
            expanded_bank_mask = bank_mask.unsqueeze(1).expand(batch_size, choice_count, -1).reshape(batch_size * choice_count, -1)
            # Compute T(type, k) and C(q) from the true option count, not padded width.
            if flat_option_mask is not None:
                true_option_counts = flat_option_mask.sum(dim=-1).clamp(min=2)  # True option counts have shape [B*Qc].
                temperature = decision_heads.choice_temperature(true_option_counts)  # type: ignore[arg-type]
            else:
                temperature = decision_heads.choice_temperature(option_count)
            simplex = decision_heads.choice(
                flat_options,
                expanded_bank,
                flat_option_mask,
                expanded_bank_mask,
                temp_scale=temperature,
                token_states=None if token_states is None else token_states.unsqueeze(1).expand(
                    batch_size, choice_count, token_states.size(1), hidden_size
                ).reshape(batch_size * choice_count, token_states.size(1), hidden_size),
                token_mask=None if token_mask is None else token_mask.unsqueeze(1).expand(
                    batch_size, choice_count, -1
                ).reshape(batch_size * choice_count, token_mask.size(-1)),
            )  # The flattened choice simplex has shape [B*Qc, K].
            simplex = simplex.view(batch_size, choice_count, option_count)
            out["choice"] = simplex
            if flat_option_mask is not None:
                out["choice_confidence"] = certainty(
                    simplex, support_mask=flat_option_mask.view(batch_size, choice_count, option_count)
                )
            else:
                out["choice_confidence"] = certainty(simplex)

        if ordinal_queries is not None:
            level_count = level_counts if level_counts is not None else 3
            if ordinal_queries.dim() == 2:
                ordinal_queries = ordinal_queries.unsqueeze(0).expand(batch_size, -1, -1)
            # Compute cardinality temperature and C(q) from the true L; callers
            # must supply the real level count rather than a padded width.
            temperature = decision_heads.score_temperature(level_count)
            simplex, lower_gate = decision_heads.score(
                ordinal_queries,
                bank_states,
                level_count,
                bank_mask,
                temp_scale=temperature,
                token_states=token_states,
                token_mask=token_mask,
            )
            out["score"] = simplex
            out["alpha"] = lower_gate
            out["score_confidence"] = certainty(simplex, support_size=level_count)

        return out

    def _exit_gate(
        self,
        head_out: dict[str, Tensor | None],
        *,
        has_noul: bool = False,  # noqa: ARG002 — noul never uses C; kept for call-site clarity
    ) -> Tensor:
        """Allow per-batch exit only when every choice/score question clears τ.

        Noul has no C, so noul questions never block exit on confidence.
        With **no** choice/score questions, exit is vacuously allowed.
        A single interior choice/score question blocks exit for the whole request.
        """
        batch_size = None
        clear_flags: list[Tensor] = []

        choice_certainty = head_out.get("choice_confidence")
        if choice_certainty is not None:
            batch_size = choice_certainty.size(0)
            # Every question in each batch item must clear the threshold.
            clear_flags.append((choice_certainty >= self.choice_tau).all(dim=-1))

        score_certainty = head_out.get("score_confidence")
        if score_certainty is not None:
            batch_size = score_certainty.size(0)
            clear_flags.append((score_certainty >= self.score_tau).all(dim=-1))

        if not clear_flags:
            # With only noul questions (or none), allow early exit.
            if batch_size is None:
                # Infer the batch size from the noul output.
                noul = head_out.get("noul")
                if noul is not None:
                    return torch.ones(noul.size(0), dtype=torch.bool, device=noul.device)
                return torch.ones(1, dtype=torch.bool)
            return torch.ones(batch_size, dtype=torch.bool)

        combined = clear_flags[0]
        for c in clear_flags[1:]:
            combined = combined & c
        return combined

    def forward(
        self,
        token_ids: Tensor,
        token_mask: Tensor | None = None,
        *,
        binary_queries: Tensor | None = None,
        binary_count: int | None = None,
        option_vectors: Tensor | None = None,
        option_mask: Tensor | None = None,
        ordinal_queries: Tensor | None = None,
        ordinal_count: int | None = None,
        level_counts: int | None = None,
        image_patches: Tensor | None = None,
        encoder_states: Tensor | None = None,
        allow_early_exit: bool = True,
        run_all_blocks: bool = False,
        stop_after_first: bool = False,
    ) -> DecisionOutput:
        """Encode the state once and answer all typed questions.

        Args:
            token_ids: ``[B, N]`` token ids. ``N > context_cap`` raises
                :class:`ContextOverflowError` rather than cropping.
            binary_queries: ``[B, Qn, D]`` or ``[Qn, D]``. If omitted and
                ``binary_count`` is set, use the learned default query.
            option_vectors: ``[B, Qc, K, D]`` option description vectors,
                with no position ids in the set head.
            ordinal_queries: ``[B, Qs, D]`` or use ``ordinal_count``.
            allow_early_exit: After block 1, exit iff every choice/score clears τ.
            run_all_blocks: Always run all blocks and ignore serve-time τ.
            stop_after_first: Training coin that stops after block 1 and applies
                the early head without consulting serve-time τ.
        """
        batch_size = token_ids.size(0)
        device = token_ids.device
        hidden_size = self.config.width

        if stop_after_first and run_all_blocks:
            raise ValueError("force_early and force_full are mutually exclusive")

        if binary_queries is None and binary_count:
            binary_queries = self.decision_heads.fallback_binary_query.expand(binary_count, hidden_size)
        if ordinal_queries is None and ordinal_count:
            ordinal_queries = self.decision_heads.fallback_ordinal_query.expand(ordinal_count, hidden_size)

        # --- Run block 1 and the early head ---
        token_states, valid_mask = self.embed_tokens(
            token_ids, token_mask, image_patches, encoder_states=encoder_states
        )
        token_states, bank_states = self.blocks[0](token_states, valid_mask)
        bank_mask = self._bank_validity(valid_mask)

        early_out = self._apply_heads(
            self.early_decision_heads,
            bank_states,
            bank_mask,
            binary_queries=binary_queries,
            option_vectors=option_vectors,
            option_mask=option_mask,
            ordinal_queries=ordinal_queries,
            level_counts=level_counts,
            token_states=token_states,
            token_mask=valid_mask,
        )
        exit_mask = self._exit_gate(early_out, has_noul=binary_queries is not None)

        if stop_after_first:
            # On the training path, stop after block 1; τ applies only at serve time.
            token_states = self.output_norm(token_states)
            return DecisionOutput(
                noul=early_out["noul"],
                choice=early_out["choice"],
                score=early_out["score"],
                lower_gate=early_out["alpha"],
                exit_flags=torch.ones(batch_size, dtype=torch.bool, device=device),
                choice_certainty=early_out["choice_confidence"],
                score_certainty=early_out["score_confidence"],
                bank_states=bank_states,
                blocks_executed=1,
            )

        if run_all_blocks or not allow_early_exit:
            exit_mask = torch.zeros(batch_size, dtype=torch.bool, device=device)

        # Run the full stack for the whole batch when any item needs it;
        # skipping per question would encode the state twice.
        all_exit = bool(exit_mask.all().item()) if exit_mask.numel() else False
        blocks_executed = 1

        if all_exit and self.config.depth > 1:
            token_states = self.output_norm(token_states)
            return DecisionOutput(
                noul=early_out["noul"],
                choice=early_out["choice"],
                score=early_out["score"],
                lower_gate=early_out["alpha"],
                exit_flags=exit_mask,
                choice_certainty=early_out["choice_confidence"],
                score_certainty=early_out["score_confidence"],
                bank_states=bank_states,
                blocks_executed=1,
            )

        # Run the blocks that remain after the early-exit decision.
        for block_index in range(1, self.config.depth):
            token_states, bank_states = self.blocks[block_index](token_states, valid_mask)
            blocks_executed += 1
        token_states = self.output_norm(token_states)
        bank_mask = self._bank_validity(valid_mask)
        if self.bank_refiner is not None:
            bank_states = self.bank_refiner(bank_states, bank_mask)

        full_out = self._apply_heads(
            self.decision_heads,
            bank_states,
            bank_mask,
            binary_queries=binary_queries,
            option_vectors=option_vectors,
            option_mask=option_mask,
            ordinal_queries=ordinal_queries,
            level_counts=level_counts,
            token_states=token_states,
            token_mask=valid_mask,
        )
        return DecisionOutput(
            noul=full_out["noul"],
            choice=full_out["choice"],
            score=full_out["score"],
            lower_gate=full_out["alpha"],
            exit_flags=torch.zeros(batch_size, dtype=torch.bool, device=device),  # Mark that the full path was taken.
            choice_certainty=full_out["choice_confidence"],
            score_certainty=full_out["score_confidence"],
            bank_states=bank_states,
            blocks_executed=blocks_executed,
        )
