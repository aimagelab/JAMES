from __future__ import annotations

import numpy as np


def detection_metrics(y: np.ndarray, p_grounded: np.ndarray) -> dict[str, float]:
    """``auroc``, ``aupr_hall`` (hallucinations as positives), ``aupr_real``."""
    from sklearn.metrics import average_precision_score, roc_auc_score

    y, s = np.asarray(y), np.asarray(p_grounded)
    return {"auroc": float(roc_auc_score(y, s)), "aupr_hall": float(average_precision_score(1 - y, -s)),
            "aupr_real": float(average_precision_score(y, s))}
