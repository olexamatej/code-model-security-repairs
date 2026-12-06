from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .common import atomic_json, digest, provenance, write_jsonl
from .extract_activations import load_cache
from .metrics import classification, performance_with_ci


def fit_probe(x, y, train, validation, rows, cs, seed, *, scale=True):
    fitted = []
    for c in cs:
        steps = []
        if scale:
            steps.append(("scale", StandardScaler()))
        steps.append(("classifier", LogisticRegression(C=c, max_iter=3000, random_state=seed)))
        model = Pipeline(steps)
        model.fit(x[train], y[train])
        metrics = classification([rows[i] for i in validation], model.decision_function(x[validation]))
        fitted.append((metrics["roc_auc"], metrics["f1"], -c, model, c))
    selected = max(fitted, key=lambda value: value[:3])
    return selected[3], selected[4]


def train(cache, output, cs=(0.01, 0.1, 1.0, 10.0), seed=42, bootstrap=500):
    if not cs or any(c <= 0 for c in cs):
        raise ValueError("C values must be positive")
    vectors, records, manifest = load_cache(cache)
    rows = [r["sample"] for r in records]
    y = np.array([r["label"] for r in rows])
    train_idx = np.array([i for i, r in enumerate(rows) if r["split"] == "train" and r["transform"] == "original"])
    valid_idx = np.array([i for i, r in enumerate(rows)
                          if r["split"] == "validation" and r["transform"] == "original"])
    for name, indices in (("train", train_idx), ("validation", valid_idx)):
        if len(indices) == 0 or set(y[indices]) != {0, 1}:
            raise ValueError(f"Need both classes in original {name} samples")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    scores = {"model": np.array([r["margin"] for r in records])}
    models, selections = {}, {}
    # Pair-level permutation preserves balanced labels and the pairing structure.
    rng = np.random.default_rng(seed)
    permuted = y.copy()
    for pair_id in sorted({rows[i]["pair_id"] for i in train_idx}):
        if rng.integers(0, 2):
            for i in train_idx:
                if rows[i]["pair_id"] == pair_id:
                    permuted[i] = 1 - permuted[i]
    for layer in range(vectors.shape[1]):
        for control, targets in ((False, y), (True, permuted)):
            name = f"{'permuted' if control else 'probe'}_layer_{layer}"
            model, c = fit_probe(vectors[:, layer], targets, train_idx, valid_idx, rows, cs, seed)
            models[name], selections[name] = model, {"C": c, "layer": layer}
            scores[name] = model.decision_function(vectors[:, layer])
    text = np.array([r["code"] for r in rows])
    vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), max_features=30000, sublinear_tf=True)
    vectorizer.fit(text[train_idx])
    text_features = vectorizer.transform(text)
    baseline, c = fit_probe(text_features, y, train_idx, valid_idx, rows, cs, seed, scale=False)
    scores["tfidf"] = baseline.decision_function(text_features)
    models["tfidf"] = Pipeline([("tfidf", vectorizer), *baseline.steps])
    selections["tfidf"] = {"C": c}
    lengths = np.array([[np.log1p(len(r["code"])), np.log1p(records[i]["tokens"])]
                        for i, r in enumerate(rows)])
    baseline, c = fit_probe(lengths, y, train_idx, valid_idx, rows, cs, seed)
    models["length"] = baseline
    selections["length"] = {"C": c}
    scores["length"] = baseline.decision_function(lengths)
    best_probe = max((name for name in scores if name.startswith("probe_")), key=lambda name: (
        classification([rows[i] for i in valid_idx], scores[name][valid_idx])["roc_auc"],
        classification([rows[i] for i in valid_idx], scores[name][valid_idx])["f1"],
        -selections[name]["layer"],
    ))
    predictions = []
    for i, row in enumerate(rows):
        predictions.append({**row, "scores": {name: float(value[i]) for name, value in scores.items()}})
    evaluation = {}
    for name, values in scores.items():
        evaluation[name] = {}
        for split in ("validation", "test"):
            indices = [i for i, r in enumerate(rows) if r["split"] == split and r["transform"] == "original"]
            evaluation[name][split] = performance_with_ci([rows[i] for i in indices], values[indices],
                                                         seed, bootstrap)
    training_id = digest({"cache": manifest["fingerprint"], "cs": list(cs), "seed": seed})
    atomic_json(output / "training.json", {
        "training_id": training_id, "cache_fingerprint": manifest["fingerprint"], "seed": seed,
        "C_grid": list(cs), "selection_split": "validation originals only", "selected_probe": best_probe,
        "selection": selections, "evaluation": evaluation, "model": manifest["model"],
        "provenance": provenance(),
        "coverage": {"input_pairs": manifest["input_pairs"], "accepted_pairs": manifest["accepted_pairs"],
                     "rejected_pairs": manifest["rejected_pairs"],
                     "samples_by_split": {split: sum(r["split"] == split for r in rows)
                                          for split in ("train", "validation", "test")}},
        "permutation": "Independent seeded flips of the two labels within each original training pair",
    })
    joblib.dump({"training_id": training_id, "models": models}, output / "probes.joblib")
    write_jsonl(output / "predictions.jsonl", predictions)
    return {"selected_probe": best_probe, "predictors": len(scores), "output": str(output)}
