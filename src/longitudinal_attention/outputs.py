"""Output dataclasses for the Longitudinal Attention module."""

from __future__ import annotations

from dataclasses import dataclass, fields

import torch

from src.attention_entropy.pid_controller import PIDState


def _dp_gather_compatible_init(cls):
    """Decorator that makes a dataclass compatible with DataParallel's gather.

    PyTorch's DataParallel gather calls ``type(out)(map(gather_map, zip(*outputs)))``
    which passes a single ``map`` object as the first positional argument.
    Standard dataclass ``__init__`` interprets that as the first field value.

    This decorator wraps ``__init__`` to detect the single-iterable pattern
    and unpack it into the correct field assignments.
    """
    original_init = cls.__init__

    def __init__(self, *args, **kwargs):
        # Detect DataParallel gather pattern: single non-Tensor iterable arg, no kwargs
        if (
            len(args) == 1
            and not kwargs
            and not isinstance(args[0], torch.Tensor)
            and hasattr(args[0], '__iter__')
        ):
            values = list(args[0])
            field_names = [f.name for f in fields(cls)]
            if len(values) == len(field_names):
                original_init(self, **dict(zip(field_names, values)))
                return
        original_init(self, *args, **kwargs)

    cls.__init__ = __init__
    return cls


@_dp_gather_compatible_init
@dataclass
class LongitudinalLayerOutput:
    hidden: torch.Tensor
    gate_values: torch.Tensor
    span_values: torch.Tensor | None
    effective_slopes: torch.Tensor | None
    attention_entropy: torch.Tensor | None = None
    enriched_certainty: torch.Tensor | None = None
    injection_rate: torch.Tensor | None = None
    dense_weights: torch.Tensor | None = None
    # PID diagnostic fields
    pid_p_term: torch.Tensor | None = None
    pid_i_term: torch.Tensor | None = None
    pid_d_term: torch.Tensor | None = None
    h_proxy: torch.Tensor | None = None
    pid_state: PIDState | None = None
    # Layer Skip diagnostic fields
    skip_mask: torch.Tensor | None = None
    skip_rate: float | None = None

    def __iter__(self):
        return (getattr(self, f.name) for f in fields(self))

    def __len__(self) -> int:
        return len(fields(self))


@_dp_gather_compatible_init
@dataclass
class LongitudinalTransformerOutput:
    logits: torch.Tensor
    hidden_states: list[torch.Tensor]
    gate_values: list[torch.Tensor]
    certainty: torch.Tensor
    loss: torch.Tensor | None = None
    enriched_certainties: list[torch.Tensor] | None = None
    all_dense_weights: list[torch.Tensor | None] | None = None
    # PID diagnostic lists
    pid_p_terms: list[torch.Tensor] | None = None
    pid_i_terms: list[torch.Tensor] | None = None
    pid_d_terms: list[torch.Tensor] | None = None
    h_proxies: list[torch.Tensor] | None = None
    # Layer Skip diagnostic lists
    skip_masks: list[torch.Tensor] | None = None
    skip_rates: list[float] | None = None

    def __iter__(self):
        return (getattr(self, f.name) for f in fields(self))

    def __len__(self) -> int:
        return len(fields(self))
