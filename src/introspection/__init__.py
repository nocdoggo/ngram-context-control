"""Architecture introspection: derived specification, tracing, and provenance.

Exists to answer reproducibility questions with artifacts rather than prose —
what runs in what order, where the recalled embedding goes, and how much of the
input embedding survives at depth.
"""

from src.introspection.provenance import (
    RetentionRecord,
    attenuation_summary,
    compare_recall_modes,
    embedding_retention,
    initial_embedding,
    render_retention,
)
from src.introspection.spec import (
    NAME_MAP,
    Step,
    active_module_order,
    build_pipeline_spec,
    model_level_spec,
    render_markdown,
    render_pseudocode,
)
from src.introspection.trace import (
    TRACKED_SUBMODULES,
    TraceRecord,
    render_trace,
    trace_layer,
    verify_spec,
)

__all__ = [
    "NAME_MAP",
    "Step",
    "build_pipeline_spec",
    "active_module_order",
    "model_level_spec",
    "render_pseudocode",
    "render_markdown",
    "TraceRecord",
    "TRACKED_SUBMODULES",
    "trace_layer",
    "verify_spec",
    "render_trace",
    "RetentionRecord",
    "embedding_retention",
    "compare_recall_modes",
    "initial_embedding",
    "render_retention",
    "attenuation_summary",
]
