from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score


def classification(rows, scores):
    if not rows:
        return {"n": 0}
    y = np.array([r["label"] for r in rows])
    scores = np.asarray(scores)
    pred = (scores >= 0).astype(int)
    pairs = {}
    for row, correct in zip(rows, y == pred):
        pairs.setdefault((row["pair_id"], row["transform"]), []).append(bool(correct))
    complete = [all(v) for v in pairs.values() if len(v) == 2]
    safe, vulnerable = y == 0, y == 1
    return {
        "n": len(y), "prevalence": float(y.mean()), "accuracy": float(accuracy_score(y, pred)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, scores)) if len(set(y)) == 2 else None,
        "false_positive_rate": float(pred[safe].mean()) if safe.any() else None,
        "false_negative_rate": float((1 - pred[vulnerable]).mean()) if vulnerable.any() else None,
        "pair_accuracy": float(np.mean(complete)) if complete else None,
        "n_pairs": len(complete), "predicted_vulnerable_rate": float(pred.mean()),
    }


def bootstrap_mean(values, groups, seed=42, repetitions=500):
    """Resample connected original groups, keeping every member/variant together."""
    values = np.asarray(values, dtype=float)
    groups = np.asarray(groups)
    units = sorted(set(groups))
    if not len(values) or repetitions < 1:
        return {"mean": None, "ci95": None, "groups": len(units)}
    means = []
    rng = np.random.default_rng(seed)
    totals = np.array([values[groups == group].sum() for group in units])
    counts = np.array([np.sum(groups == group) for group in units])
    for _ in range(repetitions):
        indices = rng.integers(0, len(units), len(units))
        means.append(float(totals[indices].sum() / counts[indices].sum()))
    return {"mean": float(values.mean()), "ci95": np.quantile(means, [.025, .975]).tolist(),
            "groups": len(units), "repetitions": repetitions,
            "warning": "Fewer than 10 independent groups" if len(units) < 10 else None}


def performance_with_ci(rows, scores, seed=42, repetitions=500):
    result = classification(rows, scores)
    if rows:
        result["accuracy_ci"] = bootstrap_mean(
            [(score >= 0) == row["label"] for row, score in zip(rows, scores)],
            [r["group_id"] for r in rows], seed, repetitions)
        paired = {}
        for row, score in zip(rows, scores):
            key = (row["pair_id"], row["transform"])
            paired.setdefault(key, {"group": row["group_id"], "correct": []})["correct"].append(
                (score >= 0) == row["label"])
        pairs = [v for v in paired.values() if len(v["correct"]) == 2]
        result["pair_accuracy_ci"] = bootstrap_mean(
            [all(v["correct"]) for v in pairs], [v["group"] for v in pairs], seed, repetitions)
    return result
