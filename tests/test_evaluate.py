import numpy as np
import pytest

from fraud_detection.model.evaluate import best_threshold, evaluate, total_cost

Y = np.array([1, 1, 0, 0, 0])
AMOUNTS = np.array([500.0, 20.0, 50.0, 50.0, 50.0])


def test_total_cost_counts_missed_fraud_and_false_alarms():
    flagged = np.array([1, 0, 1, 0, 0])  # caught the $500 fraud, missed the $20 one, 1 false alarm
    assert total_cost(Y, flagged, AMOUNTS, fp_cost=5.0) == pytest.approx(20.0 + 5.0)


def test_best_threshold_catches_expensive_fraud():
    proba = np.array([0.9, 0.2, 0.3, 0.1, 0.1])
    # flagging >= 0.2 catches both frauds but adds one $5 false alarm (0.3): cost 5
    # flagging >= 0.9 misses the $20 fraud: cost 20.  The cheaper choice wins.
    threshold = best_threshold(Y, proba, AMOUNTS, fp_cost=5.0)
    assert 0.1 < threshold <= 0.2


def test_evaluate_keys_and_cost_without_model():
    metrics = evaluate(Y, np.array([0.9, 0.2, 0.3, 0.1, 0.1]), AMOUNTS, 0.5, 5.0)
    assert set(metrics) == {
        "pr_auc",
        "precision",
        "recall",
        "threshold",
        "cost",
        "cost_without_model",
    }
    assert metrics["cost_without_model"] == 520.0  # every fraud missed
