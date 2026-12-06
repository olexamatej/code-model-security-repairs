from __future__ import annotations

from pathlib import Path

import numpy as np

from .common import atomic_json, read_json, read_jsonl
from .extract_activations import load_cache
from .metrics import bootstrap_mean, performance_with_ci


def evaluate(run, cache=None, seed=42, bootstrap=500):
    run = Path(run)
    training = read_json(run / "training.json")
    rows = read_jsonl(run / "predictions.jsonl")
    if not rows:
        raise ValueError("No predictions")
    predictors = ["model", training["selected_probe"], "tfidf", "length"]
    result = {"selected_probe": training["selected_probe"], "predictors": {}}
    for predictor in predictors:
        reports = {}
        for split in ("validation", "test"):
            originals = {r["pair_id"] + ":" + str(r["label"]): r for r in rows
                         if r["split"] == split and r["transform"] == "original"}
            variants = sorted({r["transform"] for r in rows if r["split"] == split and r["transform"] != "original"})
            reports[split] = {}
            for variant in variants:
                transformed = [r for r in rows if r["split"] == split and r["transform"] == variant]
                matched = [originals[r["pair_id"] + ":" + str(r["label"])] for r in transformed]
                before = np.array([r["scores"][predictor] for r in matched])
                after = np.array([r["scores"][predictor] for r in transformed])
                y = np.array([r["label"] for r in transformed])
                p, q = before >= 0, after >= 0
                groups = [r["group_id"] for r in transformed]

                def rate(mask, condition):
                    return float(condition[mask].mean()) if mask.any() else None

                reports[split][variant] = {
                    "matched_original": performance_with_ci(matched, before, seed, bootstrap),
                    "transformed": performance_with_ci(transformed, after, seed, bootstrap),
                    "flip_rate": float((p != q).mean()), "consistency": float((p == q).mean()),
                    "vulnerable_to_safe": rate(y == 1, p & ~q),
                    "safe_to_vulnerable": rate(y == 0, ~p & q),
                    "vulnerable_to_safe_given_detected": rate((y == 1) & p, ~q),
                    "safe_to_vulnerable_given_correct": rate((y == 0) & ~p, q),
                    "score_change": bootstrap_mean(after - before, groups, seed, bootstrap),
                    "accuracy_change": bootstrap_mean((q == y).astype(float) - (p == y), groups, seed, bootstrap),
                }
        result["predictors"][predictor] = reports
    if cache:
        vectors, records, manifest = load_cache(cache)
        if manifest["fingerprint"] != training["cache_fingerprint"]:
            raise ValueError("Training and activation cache differ")
        layer = training["selection"][training["selected_probe"]]["layer"]
        by_id = {r["sample"]["id"]: vectors[i, layer] for i, r in enumerate(records)}
        originals = {(r["pair_id"], r["label"]): r for r in rows if r["transform"] == "original"}
        drifts = []
        for row in rows:
            if row["transform"] == "original" or row["split"] != "test":
                continue
            original = originals[(row["pair_id"], row["label"])]
            a, b = by_id[original["id"]], by_id[row["id"]]
            denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
            drifts.append({"id": row["id"], "transform": row["transform"],
                           "cosine_similarity": float(np.dot(a, b) / denominator) if denominator else None,
                           "l2_drift": float(np.linalg.norm(a - b))})
        # Paired prediction separation tests sensitivity to actual security fixes.
        separation = []
        for pair_id in sorted({r["pair_id"] for r in rows if r["split"] == "test"}):
            safe, vulnerable = originals[(pair_id, 0)], originals[(pair_id, 1)]
            separation.append({"pair_id": pair_id, "group_id": safe["group_id"],
                               "margin_difference": vulnerable["scores"][training["selected_probe"]]
                               - safe["scores"][training["selected_probe"]]})
        result["embedding_drift"] = drifts
        result["security_fix_sensitivity"] = {
            "score_separation": bootstrap_mean([r["margin_difference"] for r in separation],
                                                [r["group_id"] for r in separation], seed, bootstrap),
            "pairs": separation,
        }
    atomic_json(run / "robustness.json", result)
    return {"output": str(run / "robustness.json"), "predictors": predictors}
