from __future__ import annotations

import csv
import io
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .common import atomic_text, read_json, read_jsonl


def make_report(run, intervention_dir=None):
    run = Path(run)
    training = read_json(run / "training.json")
    robustness = read_json(run / "robustness.json")
    report = run / "report"
    report.mkdir(exist_ok=True)
    rows = []
    for predictor, splits in training["evaluation"].items():
        for split, metrics in splits.items():
            rows.append({"predictor": predictor, "split": split,
                         **{k: metrics.get(k) for k in ("n", "accuracy", "f1", "roc_auc", "pair_accuracy")}})
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    atomic_text(report / "metrics.csv", stream.getvalue())
    layers = sorted((int(name.rsplit("_", 1)[1]), name) for name in training["evaluation"]
                    if name.startswith("probe_"))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for split in ("validation", "test"):
        for ax, metric in zip(axes, ("roc_auc", "f1")):
            ax.plot([i for i, _ in layers], [training["evaluation"][n][split].get(metric) for _, n in layers],
                    marker="o", label=split)
            ax.set(xlabel="Residual readout (0 = embedding)", ylabel=metric, ylim=(0, 1.05))
            ax.legend()
    fig.tight_layout()
    fig.savefig(report / "layer_probes.png", dpi=160)
    plt.close(fig)
    lines = ["# Vulnerability representation experiment", ""]
    if training["model"]["demo_only"]:
        lines += ["**DEMO ONLY: randomly initialized tiny Qwen2. These scores are a software smoke test, "
                  "not evidence about vulnerability representations.**", ""]
    lines += [f"Model: `{training['model']['config']['model']}`.",
              f"Selected probe: `{training['selected_probe']}` (validation originals only).",
              "", "![Layer probes](layer_probes.png)", "", "## Original held-out performance", "",
              "| Predictor | Accuracy | F1 | ROC-AUC | Both members correct |",
              "| --- | ---: | ---: | ---: | ---: |"]

    def fmt(value):
        return "n/a" if value is None else f"{value:.3f}"

    for name in ("model", "tfidf", "length", training["selected_probe"]):
        metrics = training["evaluation"][name]["test"]
        lines.append(f"| {name} | " + " | ".join(fmt(metrics.get(key))
                     for key in ("accuracy", "f1", "roc_auc", "pair_accuracy")) + " |")
    lines += ["", "## Transformation robustness", "",
              "| Predictor | Transform | Matched n | Accuracy change | Flip rate | Vulnerable → safe |",
              "| --- | --- | ---: | ---: | ---: | ---: |"]
    for name, splits in robustness["predictors"].items():
        for variant, metrics in splits["test"].items():
            lines.append(f"| {name} | {variant} | {metrics['transformed']['n']} | "
                         f"{fmt(metrics['accuracy_change']['mean'])} | {fmt(metrics['flip_rate'])} | "
                         f"{fmt(metrics['vulnerable_to_safe'])} |")
    if intervention_dir:
        interventions = read_json(Path(intervention_dir) / "interventions.json")
        if interventions["cache_fingerprint"] != training["cache_fingerprint"]:
            raise ValueError("Interventions and training originate from different caches")
        lines += ["", "## Causal interventions", "",
                  "Margin = log P(vulnerable answer | code) − log P(safe answer | code). "
                  "The table includes all test examples.", "",
                  "| Setting | Component / control | Transform | Mean margin change | 95% group bootstrap CI |",
                  "| --- | --- | --- | ---: | --- |"]
        plot_rows = []
        for row in interventions["summaries"]:
            if row["transform"] != "original":
                continue
            effect = row["margin_change"]
            lines.append(f"| {row['setting']} | {row['intervention']} | {row['transform']} | "
                         f"{fmt(effect['mean'])} | {effect['ci95']} |")
            if row["setting"] == "primary":
                plot_rows.append(row)
        if plot_rows:
            fig, ax = plt.subplots(figsize=(9, max(3, len(plot_rows) * .3)))
            ax.barh([r["intervention"] for r in plot_rows], [r["margin_change"]["mean"] for r in plot_rows])
            ax.axvline(0, color="black", linewidth=.5)
            ax.set_xlabel("Change in the model's own decision margin")
            fig.tight_layout()
            fig.savefig(report / "interventions.png", dpi=160)
            plt.close(fig)
            lines += ["", "![Interventions](interventions.png)"]
    predictions = read_jsonl(run / "predictions.jsonl")
    errors = [r for r in predictions if r["split"] == "test" and r["transform"] == "original"
              and (r["scores"]["model"] >= 0) != r["label"]]
    lines += ["", "## Examples for manual review", "",
              "These are prediction errors for inspection; no automatic mechanistic interpretation is asserted."]
    for row in errors[:4]:
        lines += ["", f"### {row['id']}", "",
                  f"Label: {row['label']}; model margin: {row['scores']['model']:.4f}.",
                  "", "```c", row["code"], "```"]
    lines += ["", "## Scope and limitations", "",
              "Probe decodability and effects on the model's own output are separate measurements. "
              "Zero ablation can damage general computation; label swaps, alternate prompts, random "
              "components and the loop-detection task are specificity controls, not proof of a unique circuit.",
              "", "The paired subset is balanced. Precision does not estimate performance at repository "
              "prevalence. Function context and labels may be incomplete, and pretraining overlap is unknown. "
              "Parsing and witness preservation do not prove general semantic equivalence. Unsupported "
              "transformations and overlength pairs are recorded in the data/cache audits.",
              "", "JSON artifacts contain class-specific effects, prediction collapse rates, coverage and "
              "group bootstrap intervals. Connected groups, not transformed rows, are the sampling units. "
              "Small numbers of independent groups yield unreliable uncertainty estimates.", ""]
    atomic_text(report / "report.md", "\n".join(lines))
    return {"report": str(report / "report.md")}
