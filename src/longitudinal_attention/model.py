"""LongitudinalTransformer — full Longitudinal Attention language model.

Stacks L LongitudinalAttentionLayers with shared NgramEmbeddingLayer
and CertaintyController. Implements the complete pipeline from
Section 3.6 of the paper.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from src.attention_entropy.pid_controller import PIDState
from src.certainty_controller.controller import CertaintyController
from src.longitudinal_attention.config import LongitudinalConfig
from src.longitudinal_attention.layer import LongitudinalAttentionLayer
from src.longitudinal_attention.outputs import LongitudinalTransformerOutput
from src.ngram_embedding.layer import NgramEmbeddingLayer


class LongitudinalTransformer(nn.Module):
    """Full Longitudinal Attention language model.

    Stacks L LongitudinalAttentionLayers with shared NgramEmbeddingLayer
    and CertaintyController.
    """

    def __init__(self, config: LongitudinalConfig) -> None:
        super().__init__()
        self.config = config

        # Shared embedding and controller
        self.embedding = NgramEmbeddingLayer(
            vocab_size=config.vocab_size,
            d_model=config.d_model,
            n_gram_order=config.n_gram_order,
            num_buckets=config.num_buckets,
            num_sub_tables=config.num_sub_tables,
            sub_table_dim=config.sub_table_dim,
        )
        self.controller = CertaintyController(
            d_model=config.d_model, d_u=config.d_u,
        )
        self.embed_dropout = nn.Dropout(config.dropout)

        # L layers — pass layer_idx for CCDC
        self.layers = nn.ModuleList([
            LongitudinalAttentionLayer(config, layer_idx=i)
            for i in range(config.num_layers)
        ])

        # Output
        self.final_norm = nn.LayerNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        # Weight tying
        if config.tie_weights:
            self.lm_head.weight = self.embedding.token_embedding.weight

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
        """Set enable/disable flags across all layers.

        Args:
            use_span_ctrl: If not None, set SpanCtrl flag on all layers.
            use_align_bias: If not None, set AlignBias flag on all layers.
            use_depth_gate: If not None, set DepthGate flag on all layers.
            use_entropy_controller: If not None, set AEC flag on all layers.
            use_embedding_reinjection: If not None, set CCEI flag on all layers.
            use_dense_connections: If not None, set CCDC flag on all layers.
            use_pid_controller: If not None, set PID flag on all layers.
            use_layer_skip: If not None, set layer skip flag on all layers.
        """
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
    ) -> LongitudinalTransformerOutput:
        """Run the full Longitudinal Attention model.

        Args:
            token_ids: (batch, seq_len) integer token IDs
            targets: optional (batch, seq_len) target token IDs for loss
        Returns:
            LongitudinalTransformerOutput
        """
        # Embedding
        emb_out = self.embedding(token_ids)
        h = self.embed_dropout(emb_out.combined)

        # Capture post-dropout embedding for CCEI re-injection
        h_embed = h

        # Controller (computed once, shared across layers)
        ctrl_out = self.controller(emb_out.ngram_contribution)
        certainty = ctrl_out.certainty
        features = ctrl_out.features

        # Collect all outputs for CCDC
        all_outputs: list[torch.Tensor] = [h]  # h_0 = post-dropout embedding

        # Layers — thread enriched certainty when AEC or PID enabled
        current_certainty = certainty
        hidden_states = []
        gate_values_list = []
        enriched_certainties = [] if (
            self.config.use_entropy_controller or self.config.use_pid_controller
        ) else None
        all_dense_weights: list[torch.Tensor | None] = []

        # PID state threading
        pid_state = None
        if self.config.use_pid_controller:
            B_size, T_size = h.shape[0], h.shape[1]
            pid_state = PIDState(
                i_prev=torch.zeros(B_size, T_size, device=h.device, dtype=h.dtype),
                p_prev=torch.zeros(B_size, T_size, device=h.device, dtype=h.dtype),
            )

        # PID diagnostic lists
        pid_p_terms = [] if self.config.use_pid_controller else None
        pid_i_terms = [] if self.config.use_pid_controller else None
        pid_d_terms = [] if self.config.use_pid_controller else None
        h_proxies = [] if self.config.use_pid_controller else None

        # Layer Skip diagnostic lists
        collect_skip = self.config.use_layer_skip and not self.training
        skip_masks = [] if collect_skip else None
        skip_rates = [] if collect_skip else None

        for idx, layer in enumerate(self.layers):
            # Build kwargs for optional features
            kwargs: dict = {}
            if self.config.use_embedding_reinjection:
                kwargs["embedding"] = h_embed
                kwargs["layer_idx"] = idx
            if self.config.use_dense_connections:
                kwargs["previous_outputs"] = all_outputs[:idx]
            if self.config.use_pid_controller:
                kwargs["pid_state"] = pid_state
            if collect_skip:
                kwargs["skip_tau"] = self.config.skip_tau

            layer_out = layer(h, current_certainty, features, **kwargs)
            h = layer_out.hidden
            all_outputs.append(h)
            hidden_states.append(h)
            gate_values_list.append(layer_out.gate_values)
            all_dense_weights.append(layer_out.dense_weights)

            # Thread enriched certainty to next layer
            if self.config.use_entropy_controller and layer_out.enriched_certainty is not None:
                enriched_certainties.append(layer_out.enriched_certainty)
                current_certainty = layer_out.enriched_certainty
            elif self.config.use_pid_controller and layer_out.enriched_certainty is not None:
                enriched_certainties.append(layer_out.enriched_certainty)
                current_certainty = layer_out.enriched_certainty
                pid_state = layer_out.pid_state
                pid_p_terms.append(layer_out.pid_p_term)
                pid_i_terms.append(layer_out.pid_i_term)
                pid_d_terms.append(layer_out.pid_d_term)
                h_proxies.append(layer_out.h_proxy)

            # Collect skip diagnostics
            if collect_skip:
                skip_masks.append(layer_out.skip_mask)
                skip_rates.append(layer_out.skip_rate)

        # Output head
        h = self.final_norm(h)
        logits = self.lm_head(h)

        # Loss
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits[:, :-1, :].reshape(-1, self.config.vocab_size),
                targets[:, 1:].reshape(-1),
            )

        return LongitudinalTransformerOutput(
            logits=logits,
            hidden_states=hidden_states,
            gate_values=gate_values_list,
            certainty=current_certainty,
            loss=loss,
            enriched_certainties=enriched_certainties,
            all_dense_weights=all_dense_weights if self.config.use_dense_connections else None,
            pid_p_terms=pid_p_terms,
            pid_i_terms=pid_i_terms,
            pid_d_terms=pid_d_terms,
            h_proxies=h_proxies,
            skip_masks=skip_masks,
            skip_rates=skip_rates,
        )
