"""Metrics, and the money view of a model: what do its mistakes cost?

A missed fraud costs its transaction amount. A false alarm costs a fixed review fee
(set in the config). The threshold is chosen to make the total cost as small as possible.
"""

import numpy as np
from sklearn.metrics import average_precision_score, precision_score, recall_score


def total_cost(y_true, flagged, amounts, fp_cost: float) -> float:
    missed = (y_true == 1) & (flagged == 0)
    false_alarms = (y_true == 0) & (flagged == 1)
    return float(amounts[missed].sum() + fp_cost * false_alarms.sum())


def best_threshold(y_true, proba, amounts, fp_cost: float) -> float:
    """Try 200 thresholds from 0.001 to 0.99 and return the one with the lowest total cost.
    The steps are finer at the low end (geomspace): fraud probabilities are often tiny.
    """
    candidates = np.round(np.geomspace(0.001, 0.99, 200), 4)
    costs = [total_cost(y_true, (proba >= t).astype(int), amounts, fp_cost) for t in candidates]
    return float(candidates[int(np.argmin(costs))])


def evaluate(y_true, proba, amounts, threshold: float, fp_cost: float) -> dict[str, float]:
    flagged = (proba >= threshold).astype(int)
    return {
        "pr_auc": round(float(average_precision_score(y_true, proba)), 4),
        "precision": round(float(precision_score(y_true, flagged, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, flagged, zero_division=0)), 4),
        "threshold": threshold,
        "cost": round(total_cost(y_true, flagged, amounts, fp_cost), 2),
        "cost_without_model": round(float(amounts[y_true == 1].sum()), 2),
    }
