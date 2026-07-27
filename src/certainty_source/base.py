"""CertaintySource — the pluggable front end that produces the control signal.

The Longitudinal Attention actuators (DepthGate, CCEI, SpanCtrl, AlignBias)
and the PID controller consume three generic tensors: an input embedding
``e_0``, controller features ``u_i``, and a certainty scalar ``c_i``. Nothing
downstream of that knows where they came from. This module makes that boundary
explicit so the same stack can be driven by the N-gram branch (the paper) or by
a local-context encoder in an ordinary dense Transformer (this extension).

A source must be **causal**: ``c_i`` and ``u_i`` may depend only on tokens at
positions ``<= i``. Violating this leaks the future into the attention
modulation, and the resulting perplexity is meaningless. ``tests/
test_certainty_source.py`` checks this by perturbation for every source.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import torch
from torch import nn


@dataclass
class CertaintySourceOutput:
    """What every certainty source hands to the Longitudinal stack.

    Attributes:
        embedding: (batch, seq_len, d_model) — the input representation e_0
            fed to layer 0 and re-injected by CCEI.
        features:  (batch, seq_len, d_u) — controller features u_i, used by
            AlignBias's optional content-alignment term.
        certainty: (batch, seq_len) — the control signal c_i in [0, 1].
        aux_loss:  optional scalar auxiliary objective owned by the source
            (e.g. the local draft head's next-token loss). None if the source
            trains purely through the LM loss.
        local_entropy: (batch, seq_len) — optional diagnostic; the normalized
            entropy of the source's local predictive distribution, when it has
            one.
    """

    embedding: torch.Tensor
    features: torch.Tensor
    certainty: torch.Tensor
    aux_loss: torch.Tensor | None = None
    local_entropy: torch.Tensor | None = None


class CertaintySource(nn.Module, ABC):
    """Base class for control-signal front ends.

    Subclasses own the token embedding table (so the LM head can be weight-tied
    to it) and must produce a causal certainty signal.
    """

    token_embedding: nn.Embedding

    @abstractmethod
    def forward(
        self,
        token_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
    ) -> CertaintySourceOutput:
        """Map token ids to (embedding, features, certainty).

        Args:
            token_ids: (batch, seq_len) integer token ids.
            targets: (batch, seq_len) optional targets, used only by sources
                that carry an auxiliary objective.
        """
        raise NotImplementedError


class FeatureHead(nn.Module):
    """LayerNorm → Linear(d_model → d_u): the shared u_i projection (Eq. 5)."""

    def __init__(self, d_model: int, d_u: int) -> None:
        super().__init__()
        self.layer_norm = nn.LayerNorm(d_model)
        self.projection = nn.Linear(d_model, d_u, bias=False)
        nn.init.xavier_uniform_(self.projection.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.projection(self.layer_norm(x))
