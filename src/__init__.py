"""Closed-Loop Ordinal Visual Token Modulation (CL-Bridge) core modules."""

from .parsing import (
    PROMPT_PREFIX,
    BINS,
    BIN2IDX,
    ALL_5CLS,
    extract_bin,
    size_label,
    token_f1,
)
from .stats_audit import (
    cluster_bootstrap_ci,
    mcnemar_exact,
    holm_bonferroni,
    compute_polyp_metrics,
)

__all__ = [
    "PROMPT_PREFIX",
    "BINS",
    "BIN2IDX",
    "ALL_5CLS",
    "extract_bin",
    "size_label",
    "token_f1",
    "cluster_bootstrap_ci",
    "mcnemar_exact",
    "holm_bonferroni",
    "compute_polyp_metrics",
]

try:
    from .heads import (
        CEHead,
        CoralHead,
        SACornHead,
        CLBridgeHead,
        sacorn_cumprobs,
        sacorn_probs,
        sacorn_predict,
    )
    from .losses import corn_loss_fn, sacorn_loss

    __all__ += [
        "CEHead",
        "CoralHead",
        "SACornHead",
        "CLBridgeHead",
        "sacorn_cumprobs",
        "sacorn_probs",
        "sacorn_predict",
        "corn_loss_fn",
        "sacorn_loss",
    ]
except ImportError:
    pass
