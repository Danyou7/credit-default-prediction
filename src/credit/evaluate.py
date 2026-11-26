"""Model evaluation metrics. Convention: y = 1 means default, p = predicted probability of default."""

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score, roc_curve


def gini(y: np.ndarray, p: np.ndarray) -> float:
    """Gini = 2*AUC - 1: 0 = random ranking, 1 = perfect ranking (credit-industry standard)."""
    return 2 * roc_auc_score(y, p) - 1


def ks_statistic(y: np.ndarray, p: np.ndarray) -> float:
    """Max distance between the score distributions of defaulters and non-defaulters (= max TPR - FPR)."""
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.max(tpr - fpr))


def total_cost(
    y: np.ndarray, p: np.ndarray, threshold: float, cost_fp: float, cost_fn: float
) -> float:
    """Business cost when rejecting every applicant with p >= threshold.

    FP = good applicant rejected (lost margin), FN = defaulter approved (credit loss).
    """
    reject = p >= threshold
    fp = np.sum(reject & (y == 0))
    fn = np.sum(~reject & (y == 1))
    return float(fp * cost_fp + fn * cost_fn)


def threshold_metrics(y: np.ndarray, p: np.ndarray, threshold: float) -> dict[str, float]:
    """Recall, precision and approval rate when rejecting every applicant with p >= threshold."""
    reject = p >= threshold
    tp = np.sum(reject & (y == 1))
    return {
        "recall": tp / max(np.sum(y == 1), 1),  # share of defaulters caught
        "precision": tp / max(np.sum(reject), 1),  # share of rejections that were real defaulters
        "approval_rate": float(np.mean(~reject)),
        "default_rate_approved": float(np.mean(y[~reject])) if np.any(~reject) else float("nan"),
    }


def score_all(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    """Threshold-free metrics used to compare models during screening."""
    y, p = np.asarray(y), np.asarray(p)
    return {
        "auc": roc_auc_score(y, p),
        "gini": gini(y, p),
        "ks": ks_statistic(y, p),
        "pr_auc": average_precision_score(y, p),
        "brier": brier_score_loss(y, p),
    }
