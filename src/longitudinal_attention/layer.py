"""LongitudinalAttentionLayer — integrated per-layer pipeline.

Composes SpanCtrl + AlignBias + CausalSelfAttention + DepthGate + FeedForward
into a single per-layer module implementing Section 3.6 of the paper.
"""

from __future__ import annotations

import torch
from torch import nn

from src.align_bias.align_bias import AlignBias
from src.attention_entropy.controller import AttentionEntropyController
from src.attention_entropy.pid_controller import PIDAttentionController, PIDState
from src.dense_connections.ccdc import CertaintyConditionedDenseConnections
from src.depth_gate.depth_gate import DepthGate
from src.embedding_reinjection.reinjection import EmbeddingReinjection
from src.layer_skip.layer_skip import LayerSkipController
from src.longitudinal_attention.config import LongitudinalConfig
from src.longitudinal_attention.outputs import LongitudinalLayerOutput
from src.span_ctrl.span_ctrl import SpanCtrl
from src.toy_transformer.attention import CausalSelfAttention
from src.toy_transformer.feedforward import FeedForward


class LongitudinalAttentionLayer(nn.Module):
    """Integrated per-layer pipeline: SpanCtrl + AlignBias + Attention + DepthGate + FFN.

    Each sub-module (SpanCtrl, AlignBias, DepthGate, CCEI, CCDC) can be
    individually enabled/disabled via boolean flags for ablation and
    curriculum training.
    """

    def __init__(self, config: LongitudinalConfig, layer_idx: int = 0) -> None:
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx

        # Enable flags (mutable at runtime)
        self.use_span_ctrl = config.use_span_ctrl
        self.use_align_bias = config.use_align_bias
        self.use_depth_gate = config.use_depth_gate
        self.use_embedding_reinjection = config.use_embedding_reinjection
        self.use_dense_connections = config.use_dense_connections
        self.recall_mode = config.recall_mode

        # CCDC (only for layers > 0, conditional on layer_idx)
        self.ccdc: CertaintyConditionedDenseConnections | None = None
        if layer_idx > 0:
            self.ccdc = CertaintyConditionedDenseConnections(num_sources=layer_idx)

        # Sub-modules (always instantiated for checkpoint compatibility)
        self.embedding_reinjection = EmbeddingReinjection(
            alpha_max=config.reinjection_alpha_max,
        )
        self.span_ctrl = SpanCtrl(
            num_heads=config.num_heads,
            s_min=config.s_min,
            s_max_init=config.s_max_init,
            tau=config.tau,
        )
        self.align_bias = AlignBias(
            num_heads=config.num_heads,
            beta0_init=config.beta0_init,
            beta1_init=config.beta1_init,
            content_align=config.content_align,
            d_u=config.d_u if config.content_align else None,
        )
        self.depth_gate = DepthGate(
            d_model=config.d_model,
            g_min=config.g_min,
            theta_init=config.theta_init,
            lambda_r_init=config.lambda_r_init,
            lambda_c_init=config.lambda_c_init,
        )

        # Attention and FFN (same structure as TransformerBlock)
        self.attn_norm = nn.LayerNorm(config.d_model)
        self.attn = CausalSelfAttention(config)
        self.ffn_norm = nn.LayerNorm(config.d_model)
        self.ffn = FeedForward(config)

        # Attention Entropy Controller (always instantiated for checkpoint compatibility)
        self.use_entropy_controller = config.use_entropy_controller
        self.entropy_controller = AttentionEntropyController(eps=config.entropy_eps)

        # PID Attention Controller (always instantiated for checkpoint compatibility)
        self.use_pid_controller = config.use_pid_controller
        self.pid_controller = PIDAttentionController(
            h_target=config.pid_h_target, i_max=config.pid_i_max,
        )

        # Layer Skip Controller (conditional — inference-only)
        self.use_layer_skip = config.use_layer_skip
        self.layer_skip_controller: LayerSkipController | None = (
            LayerSkipController(skip_block_size=config.skip_block_size)
            if config.use_layer_skip
            else None
        )

    def forward(
        self,
        hidden: torch.Tensor,
        certainty: torch.Tensor,
        features: torch.Tensor,
        embedding: torch.Tensor | None = None,
        layer_idx: int | None = None,
        previous_outputs: list[torch.Tensor] | None = None,
        pid_state: PIDState | None = None,
        skip_tau: float = 0.8,
    ) -> LongitudinalLayerOutput:
        """Run one Longitudinal Attention layer.

        Args:
            hidden: (batch, seq_len, d_model) — current hidden state
            certainty: (batch, seq_len) — shared certainty signal
            features: (batch, seq_len, d_u) — shared controller features
            embedding: (batch, seq_len, d_model) — original combined embedding
                (required when use_embedding_reinjection is True)
            layer_idx: 0-based layer index
                (required when use_embedding_reinjection is True)
            previous_outputs: list of (batch, seq_len, d_model) tensors
                [h_0, ..., h_{l-1}]. Required when use_dense_connections
                is True and layer_idx > 0.
            pid_state: PID state from previous layer (required when
                use_layer_skip is True in inference mode).
            skip_tau: Skip threshold in (0, 1). Default 0.8.
        Returns:
            LongitudinalLayerOutput
        """
        # Save input hidden for skip identity path
        hidden_input = hidden
        # Step 0a: CCDC — dense connections (before CCEI and SpanCtrl)
        dense_weights = None
        if self.use_dense_connections and self.ccdc is not None:
            if previous_outputs is None:
                raise ValueError(
                    "previous_outputs is required when "
                    "use_dense_connections is enabled and layer_idx > 0"
                )
            if len(previous_outputs) != self.layer_idx:
                raise ValueError(
                    f"Expected {self.layer_idx} previous outputs, "
                    f"got {len(previous_outputs)}"
                )
            ccdc_out = self.ccdc(previous_outputs, certainty)
            hidden = ccdc_out.combined_input
            dense_weights = ccdc_out.dense_weights

        # Step 0b: CCEI / LocalRecall — embedding re-injection (before SpanCtrl)
        #
        # Where the recalled state goes is a substantive design question, so
        # ``recall_mode`` makes both readings explicit rather than implicit:
        #
        #   "residual"       (default, and what the paper evaluates) — the
        #       re-injected state REPLACES the hidden state. It becomes the base
        #       of the residual update below and therefore propagates into layer
        #       l+1. This is the variant that can counteract attenuation, since
        #       attenuation is a property of the residual stream.
        #   "attention_only" — the re-injected state is used solely as the
        #       attention sub-layer's input. The residual base stays un-recalled,
        #       so nothing of e_0 is carried forward beyond its effect on
        #       AttnOut. Provided as an ablation of the mechanism.
        #
        # ``recalled`` is the attention input; ``hidden`` is the residual base.
        # In "residual" mode they are the same tensor, so that path is
        # bit-identical to a version without this branch.
        injection_rate = None
        recalled = hidden
        if self.use_embedding_reinjection:
            if embedding is None or layer_idx is None:
                raise ValueError(
                    "embedding and layer_idx are required when "
                    "use_embedding_reinjection is enabled"
                )
            reinj_out = self.embedding_reinjection(
                hidden, embedding, certainty, layer_idx,
            )
            injection_rate = reinj_out.injection_rate
            if self.recall_mode == "residual":
                hidden = reinj_out.hidden
                recalled = hidden
            else:  # "attention_only"
                recalled = reinj_out.hidden

        # --- NEW: Skip Check (between CCEI and SpanCtrl) ---
        skip_out = None
        if not self.training and self.use_layer_skip:
            if self.layer_skip_controller is None:
                raise ValueError(
                    "LayerSkipController is None but use_layer_skip is True"
                )
            if pid_state is None:
                raise ValueError(
                    "pid_state is required for layer skipping in inference mode"
                )
            skip_out = self.layer_skip_controller(
                certainty, pid_state.i_prev, skip_tau,
            )

        # Step 1: SpanCtrl
        attn_mask = None
        span_values = None
        if self.use_span_ctrl:
            span_out = self.span_ctrl(certainty)
            attn_mask = span_out.mask
            span_values = span_out.spans

        # Step 2: AlignBias
        attn_bias = None
        effective_slopes = None
        if self.use_align_bias:
            align_out = self.align_bias(
                certainty, features if self.config.content_align else None
            )
            attn_bias = align_out.bias
            effective_slopes = align_out.effective_slopes

        # Step 3: Attention (pre-LN)
        if self.use_pid_controller:
            if self.config.entropy_mode == "exact":
                attn_out, entropy_signal = self.attn(
                    self.attn_norm(recalled),
                    attn_mask=attn_mask, attn_bias=attn_bias,
                    return_exact_entropy=True,
                )
            else:
                attn_out, entropy_signal = self.attn(
                    self.attn_norm(recalled),
                    attn_mask=attn_mask, attn_bias=attn_bias,
                    return_lse=True,
                )
        elif self.use_entropy_controller:
            attn_out, per_head_entropy = self.attn(
                self.attn_norm(recalled), attn_mask=attn_mask, attn_bias=attn_bias,
                return_entropy=True, entropy_eps=self.entropy_controller.eps,
            )
        else:
            attn_out = self.attn(
                self.attn_norm(recalled), attn_mask=attn_mask, attn_bias=attn_bias,
            )

        # Step 3.5: Certainty enrichment (PID or AEC)
        attention_entropy = None
        enriched_certainty = None
        pid_p_term = None
        pid_i_term = None
        pid_d_term = None
        h_proxy_out = None
        pid_state_out = None

        if self.use_pid_controller:
            pid_out = self.pid_controller(
                entropy_signal, certainty,
                seq_len=hidden.shape[1], pid_state=pid_state,
            )
            enriched_certainty = pid_out.enriched_certainty
            pid_p_term = pid_out.p_term
            pid_i_term = pid_out.i_term
            pid_d_term = pid_out.d_term
            h_proxy_out = pid_out.h_proxy
            pid_state_out = pid_out.pid_state
        elif self.use_entropy_controller:
            aec_out = self.entropy_controller(
                per_head_entropy, certainty, seq_len=hidden.shape[1],
            )
            enriched_certainty = aec_out.enriched_certainty
            attention_entropy = aec_out.attention_entropy

        # Step 4: Residual update
        if self.use_depth_gate:
            dg_out = self.depth_gate(attn_out, hidden, certainty)
            h = dg_out.updated_hidden
            gate_values = dg_out.gate_values
        else:
            h = hidden + attn_out
            gate_values = torch.ones(
                hidden.shape[0], hidden.shape[1],
                device=hidden.device, dtype=hidden.dtype,
            )

        # Step 5: FFN with pre-LN and residual
        h = h + self.ffn(self.ffn_norm(h))

        # Step 6: Merge skip + compute tokens
        skip_mask_out = None
        skip_rate_out = None
        if skip_out is not None:
            skip_expanded = skip_out.skip_mask.unsqueeze(-1)  # (B, T, 1)
            h = torch.where(skip_expanded, hidden_input, h)
            skip_mask_out = skip_out.skip_mask
            skip_rate_out = skip_out.skip_rate

        return LongitudinalLayerOutput(
            hidden=h,
            gate_values=gate_values,
            span_values=span_values,
            effective_slopes=effective_slopes,
            attention_entropy=attention_entropy,
            enriched_certainty=enriched_certainty,
            injection_rate=injection_rate,
            dense_weights=dense_weights,
            pid_p_term=pid_p_term,
            pid_i_term=pid_i_term,
            pid_d_term=pid_d_term,
            h_proxy=h_proxy_out,
            pid_state=pid_state_out,
            skip_mask=skip_mask_out,
            skip_rate=skip_rate_out,
        )
