"""TransformerBlock — single Transformer layer with pre-LN and exposed AttnOut."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from src.toy_transformer.attention import CausalSelfAttention
from src.toy_transformer.config import TransformerConfig
from src.toy_transformer.feedforward import FeedForward


@dataclass
class BlockOutput:
    """Output of a single TransformerBlock.

    Attributes
    ----------
    hidden_states:
        Final block output of shape ``(batch, seq_len, d_model)``.
    attn_out:
        Attention output *before* the residual add, shape ``(batch, seq_len, d_model)``.
        Exposed separately so that DepthGate can intercept it.
    """

    hidden_states: torch.Tensor
    attn_out: torch.Tensor


class TransformerBlock(nn.Module):
    """Single Transformer layer with pre-LN and exposed AttnOut.

    Architecture::

        attn_out = attn(LN(x))
        h = x + attn_out          # residual add (interceptable by DepthGate)
        h = h + ffn(LN(h))        # FFN residual add

    Parameters
    ----------
    config:
        A :class:`TransformerConfig` instance holding all hyperparameters.
    """

    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        self.attn_norm = nn.LayerNorm(config.d_model)
        self.ffn_norm = nn.LayerNorm(config.d_model)
        self.attn = CausalSelfAttention(config)
        self.ffn = FeedForward(config)

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        attn_bias: torch.Tensor | None = None,
    ) -> BlockOutput:
        """Run one Transformer layer.

        Parameters
        ----------
        x:
            Input hidden states of shape ``(batch, seq_len, d_model)``.
        attn_mask:
            Optional additive mask for attention logits.
        attn_bias:
            Optional additive bias for attention logits.

        Returns
        -------
        BlockOutput
            Contains ``hidden_states`` (final output) and ``attn_out``
            (attention output before residual add).
        """
        # Pre-LN attention sublayer
        attn_out = self.attn(self.attn_norm(x), attn_mask=attn_mask, attn_bias=attn_bias)
        h = x + attn_out  # residual add

        # Pre-LN FFN sublayer
        h = h + self.ffn(self.ffn_norm(h))

        return BlockOutput(hidden_states=h, attn_out=attn_out)
