"""ToyTransformer — autoregressive Transformer decoder with N-gram embedding."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from src.ngram_embedding.layer import NgramEmbeddingLayer
from src.toy_transformer.block import TransformerBlock
from src.toy_transformer.config import TransformerConfig


@dataclass
class TransformerOutput:
    """Output of the ToyTransformer forward pass.

    Attributes
    ----------
    logits:
        Vocabulary logits of shape ``(batch, seq_len, vocab_size)``.
    loss:
        Scalar cross-entropy loss, present only when ``targets`` are provided.
    attn_outs:
        Per-layer AttnOut tensors (before residual add) for DepthGate integration.
    ngram_contribution:
        N-gram contribution from the embedding layer, shape ``(batch, seq_len, d_model)``.
    """

    logits: torch.Tensor
    loss: torch.Tensor | None
    attn_outs: list[torch.Tensor]
    ngram_contribution: torch.Tensor


class ToyTransformer(nn.Module):
    """Autoregressive Transformer decoder with N-gram embedding.

    Architecture::

        token_ids → NgramEmbeddingLayer → Dropout
        → TransformerBlock × L (collecting AttnOut per layer)
        → LayerNorm → Linear head (tied weights) → logits

    Parameters
    ----------
    config:
        A :class:`TransformerConfig` instance holding all hyperparameters.
    """

    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        self.config = config
        self.embedding = NgramEmbeddingLayer(
            vocab_size=config.vocab_size,
            d_model=config.d_model,
            n_gram_order=config.n_gram_order,
            num_buckets=config.num_buckets,
            num_sub_tables=config.num_sub_tables,
            sub_table_dim=config.sub_table_dim,
        )
        self.embed_dropout = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList(
            [TransformerBlock(config) for _ in range(config.num_layers)]
        )
        self.final_norm = nn.LayerNorm(config.d_model)
        # Output head — weight tied with token embedding
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.lm_head.weight = self.embedding.token_embedding.weight

    def forward(
        self,
        token_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
        attn_mask: torch.Tensor | None = None,
        attn_bias: torch.Tensor | None = None,
    ) -> TransformerOutput:
        """Run the full model forward pass.

        Parameters
        ----------
        token_ids:
            Input token IDs of shape ``(batch, seq_len)``.
        targets:
            Optional target token IDs of shape ``(batch, seq_len)`` for loss computation.
        attn_mask:
            Optional additive mask forwarded to every TransformerBlock.
        attn_bias:
            Optional additive bias forwarded to every TransformerBlock.

        Returns
        -------
        TransformerOutput
            Contains logits, optional loss, per-layer attn_outs, and ngram_contribution.
        """
        # 1. Embedding
        emb_output = self.embedding(token_ids)
        h = self.embed_dropout(emb_output.combined)

        # 2. Transformer blocks
        attn_outs: list[torch.Tensor] = []
        for block in self.blocks:
            block_out = block(h, attn_mask=attn_mask, attn_bias=attn_bias)
            attn_outs.append(block_out.attn_out)
            h = block_out.hidden_states

        # 3. Final norm + projection
        h = self.final_norm(h)
        logits = self.lm_head(h)

        # 4. Optional loss (shifted autoregressive)
        loss = None
        if targets is not None:
            V = logits.size(-1)
            loss = F.cross_entropy(
                logits[:, :-1].reshape(-1, V),
                targets[:, 1:].reshape(-1),
            )

        return TransformerOutput(
            logits=logits,
            loss=loss,
            attn_outs=attn_outs,
            ngram_contribution=emb_output.ngram_contribution,
        )
