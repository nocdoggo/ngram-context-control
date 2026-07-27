"""DenseLongitudinalTransformer — the framework on an ordinary Transformer.

The only thing that changes relative to ``LongitudinalTransformer`` is the
input stage: a pluggable ``CertaintySource`` replaces the hard-wired N-gram
embedding + controller. Every layer is an unmodified
``LongitudinalAttentionLayer``, so DepthGate, CCEI, SpanCtrl, AlignBias, the
PID controller and layer skipping are the same objects the paper evaluates —
none of them ever referenced the N-gram branch.

The per-layer threading (enriched certainty forward to layer l+1, PID state
across depth) is kept identical to the N-gram model so the two are comparable
rung for rung.
"""

from __future__ import annotations

from dataclasses import dataclass, fields

import torch
import torch.nn.functional as F
from torch import nn

from src.attention_entropy.pid_controller import PIDState
from src.certainty_source import build_certainty_source
from src.dense_longitudinal.config import DenseLongitudinalConfig
from src.longitudinal_attention.layer import LongitudinalAttentionLayer


@dataclass
class DenseLongitudinalOutput:
    """Mirrors ``LongitudinalTransformerOutput``, plus source diagnostics.

    ``loss`` is the full training objective (LM + weighted auxiliary loss);
    ``lm_loss`` is the plain cross-entropy and is what perplexity should be
    computed from. They are equal unless the source carries an auxiliary
    objective.
    """

    logits: torch.Tensor
    hidden_states: list[torch.Tensor]
    gate_values: list[torch.Tensor]
    certainty: torch.Tensor
    loss: torch.Tensor | None = None
    lm_loss: torch.Tensor | None = None
    aux_loss: torch.Tensor | None = None
    source_certainty: torch.Tensor | None = None
    local_entropy: torch.Tensor | None = None
    enriched_certainties: list[torch.Tensor] | None = None
    pid_p_terms: list[torch.Tensor] | None = None
    pid_i_terms: list[torch.Tensor] | None = None
    pid_d_terms: list[torch.Tensor] | None = None
    h_proxies: list[torch.Tensor] | None = None
    skip_masks: list[torch.Tensor] | None = None
    skip_rates: list[float] | None = None

    def __iter__(self):
        return (getattr(self, f.name) for f in fields(self))

    def __len__(self) -> int:
        return len(fields(self))


class DenseLongitudinalTransformer(nn.Module):
    """Longitudinal Attention over a dense Transformer backbone."""

    def __init__(self, config: DenseLongitudinalConfig) -> None:
        super().__init__()
        self.config = config

        self.source = build_certainty_source(config)
        self.embed_dropout = nn.Dropout(config.dropout)

        self.layers = nn.ModuleList([
            LongitudinalAttentionLayer(config, layer_idx=i)
            for i in range(config.num_layers)
        ])

        self.final_norm = nn.LayerNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        if config.tie_weights:
            self.lm_head.weight = self.source.token_embedding.weight

    def fit_certainty_source(self, tokens: torch.Tensor) -> None:
        """Fit a statistics-based certainty source on the training corpus.

        Only ``certainty_source="ngram_stats"`` needs this, and it needs it
        *before* the first forward pass — the source raises otherwise rather
        than silently emitting a constant signal. Fitting is a single pass over
        the token stream and touches no learnable parameter.
        """
        fit = getattr(self.source, "fit", None)
        if fit is None:
            raise TypeError(
                f"certainty_source={self.config.certainty_source!r} has no "
                "statistics to fit"
            )
        fit(tokens)

    def set_module_flags(
        self,
        use_span_ctrl: bool | None = None,
        use_align_bias: bool | None = None,
        use_depth_gate: bool | None = None,
        use_entropy_controller: bool | None = None,
        use_embedding_reinjection: bool | None = None,
        use_dense_connections: bool | None = None,
        use_pid_controller: bool | None = None,
        use_layer_skip: bool | None = None,
    ) -> None:
        """Toggle sub-modules across all layers (curriculum / ablation)."""
        for layer in self.layers:
            if use_span_ctrl is not None:
                layer.use_span_ctrl = use_span_ctrl
            if use_align_bias is not None:
                layer.use_align_bias = use_align_bias
            if use_depth_gate is not None:
                layer.use_depth_gate = use_depth_gate
            if use_entropy_controller is not None:
                layer.use_entropy_controller = use_entropy_controller
            if use_embedding_reinjection is not None:
                layer.use_embedding_reinjection = use_embedding_reinjection
            if use_dense_connections is not None:
                layer.use_dense_connections = use_dense_connections
            if use_pid_controller is not None:
                layer.use_pid_controller = use_pid_controller
            if use_layer_skip is not None:
                layer.use_layer_skip = use_layer_skip

    def forward(
        self,
        token_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
    ) -> DenseLongitudinalOutput:
        cfg = self.config

        # --- Input stage: the only N-gram-specific part, now pluggable ---
        src = self.source(token_ids, targets=targets)
        h = self.embed_dropout(src.embedding)
        h_embed = h                      # e_0, re-injected by CCEI
        certainty = src.certainty
        features = src.features

        all_outputs: list[torch.Tensor] = [h]
        current_certainty = certainty
        hidden_states: list[torch.Tensor] = []
        gate_values_list: list[torch.Tensor] = []
        enriched_certainties = [] if (
            cfg.use_entropy_controller or cfg.use_pid_controller
        ) else None

        pid_state = None
        if cfg.use_pid_controller:
            B, T = h.shape[0], h.shape[1]
            pid_state = PIDState(
                i_prev=torch.zeros(B, T, device=h.device, dtype=h.dtype),
                p_prev=torch.zeros(B, T, device=h.device, dtype=h.dtype),
            )

        pid_p_terms = [] if cfg.use_pid_controller else None
        pid_i_terms = [] if cfg.use_pid_controller else None
        pid_d_terms = [] if cfg.use_pid_controller else None
        h_proxies = [] if cfg.use_pid_controller else None

        collect_skip = cfg.use_layer_skip and not self.training
        skip_masks = [] if collect_skip else None
        skip_rates = [] if collect_skip else None

        for idx, layer in enumerate(self.layers):
            kwargs: dict = {}
            if cfg.use_embedding_reinjection:
                kwargs["embedding"] = h_embed
                kwargs["layer_idx"] = idx
            if cfg.use_dense_connections:
                kwargs["previous_outputs"] = all_outputs[:idx]
            if cfg.use_pid_controller:
                kwargs["pid_state"] = pid_state
            if collect_skip:
                kwargs["skip_tau"] = cfg.skip_tau

            layer_out = layer(h, current_certainty, features, **kwargs)
            h = layer_out.hidden
            all_outputs.append(h)
            hidden_states.append(h)
            gate_values_list.append(layer_out.gate_values)

            if layer_out.enriched_certainty is not None and (
                cfg.use_entropy_controller or cfg.use_pid_controller
            ):
                enriched_certainties.append(layer_out.enriched_certainty)
                current_certainty = layer_out.enriched_certainty
                if cfg.use_pid_controller:
                    pid_state = layer_out.pid_state
                    pid_p_terms.append(layer_out.pid_p_term)
                    pid_i_terms.append(layer_out.pid_i_term)
                    pid_d_terms.append(layer_out.pid_d_term)
                    h_proxies.append(layer_out.h_proxy)

            if collect_skip:
                skip_masks.append(layer_out.skip_mask)
                skip_rates.append(layer_out.skip_rate)

        h = self.final_norm(h)
        logits = self.lm_head(h)

        loss = lm_loss = None
        if targets is not None:
            lm_loss = F.cross_entropy(
                logits[:, :-1, :].reshape(-1, cfg.vocab_size),
                targets[:, 1:].reshape(-1),
            )
            loss = lm_loss
            if src.aux_loss is not None:
                loss = lm_loss + cfg.draft_loss_weight * src.aux_loss

        return DenseLongitudinalOutput(
            logits=logits,
            hidden_states=hidden_states,
            gate_values=gate_values_list,
            certainty=current_certainty,
            loss=loss,
            lm_loss=lm_loss,
            aux_loss=src.aux_loss,
            source_certainty=certainty,
            local_entropy=src.local_entropy,
            enriched_certainties=enriched_certainties,
            pid_p_terms=pid_p_terms,
            pid_i_terms=pid_i_terms,
            pid_d_terms=pid_d_terms,
            h_proxies=h_proxies,
            skip_masks=skip_masks,
            skip_rates=skip_rates,
        )
