from __future__ import annotations

import random
from dataclasses import replace
from pathlib import Path

import numpy as np

from .common import Sample, atomic_json, digest, provenance, read_json, write_jsonl
from .extract_activations import config_from_cache, load_cache
from .metrics import bootstrap_mean, classification
from .model import Component, Runner
from .transform_code import tokenize


def cached_result(directory, identity, compute):
    path = Path(directory) / (digest(identity) + ".json")
    if path.exists():
        result = read_json(path)
        if result["identity"] != identity:
            raise ValueError("Intervention checkpoint identity mismatch")
        return result["result"]
    result = compute()
    atomic_json(path, {"identity": identity, "result": result})
    return result


def select(cache, output, top_k=2, head_sweep=False):
    if top_k < 1:
        raise ValueError("top_k must be positive")
    _, records, manifest = load_cache(cache)
    execution_provenance = provenance()
    execution_hash = digest({k: execution_provenance[k] for k in ("source_hash", "versions")})
    runner = Runner(config_from_cache(manifest))
    if runner.metadata != manifest["model"]:
        raise ValueError("Loaded model revision differs from the activation cache")
    rows = [r for r in records if r["sample"]["split"] == "validation"
            and r["sample"]["transform"] == "original"]
    if not rows:
        raise ValueError("No original validation samples")
    output = Path(output)
    candidates = [Component(layer, kind) for layer in range(len(runner.layers)) for kind in ("attention", "mlp")]
    sweep = []

    def measure(component):
        effects = []
        for row in rows:
            sample = Sample(**row["sample"])
            identity = {"cache": manifest["fingerprint"], "stage": "selection",
                        "execution_hash": execution_hash,
                        "component": component.to_dict(), "sample": sample.id}
            # JSON round trip canonicalizes tuples in checkpoint identities.
            identity["component"]["heads"] = list(component.heads)
            value = cached_result(output / "selection-checkpoints", identity, lambda: {
                "margin": runner.margin(runner.encode(sample)[1], component)})
            effects.append(value["margin"] - row["margin"])
        signed_damage = [-effect * (2 * row["sample"]["label"] - 1) for row, effect in zip(rows, effects)]
        return {"component": component.to_dict(), "name": component.name,
                "mean_absolute_margin_change": float(np.mean(np.abs(effects))),
                "mean_signed_damage": float(np.mean(signed_damage)),
                "margin_change": bootstrap_mean(effects, [r["sample"]["group_id"] for r in rows],
                                                runner.config.seed), "n": len(rows)}

    for component in candidates:
        sweep.append(measure(component))
        print(f"Validation sweep: {component.name}", flush=True)
    if head_sweep:
        # Choose the attention layer using validation interventions, then query heads.
        attention = max((r for r in sweep if r["component"]["kind"] == "attention"),
                        key=lambda r: r["mean_absolute_margin_change"])
        for head in range(runner.n_heads):
            component = Component(attention["component"]["layer"], "head", (head,))
            sweep.append(measure(component))
    ranked = sorted(sweep, key=lambda row: (-row["mean_absolute_margin_change"], row["name"]))
    selection = {"cache_fingerprint": manifest["fingerprint"], "model": manifest["model"],
                 "execution_hash": execution_hash,
                 "selection_split": "validation originals only; all predictions included",
                 "ranking": "mean absolute change in the model's own decision margin",
                 "selected": [r["component"] for r in ranked[:top_k]], "sweep": sweep}
    atomic_json(output / "selection.json", selection)
    return {"selection": str(output / "selection.json"), "selected": ranked[:top_k]}


def random_controls(selected, runner, repeats, seed):
    rng = random.Random(seed)
    controls = []
    for component in selected:
        for repeat in range(repeats):
            if component.kind == "head":
                candidates = [h for h in range(runner.n_heads) if h not in component.heads]
                if len(candidates) < len(component.heads):
                    candidates = list(range(runner.n_heads))
                control = Component(component.layer, "head", tuple(sorted(rng.sample(candidates, len(component.heads)))))
            else:
                candidates = [i for i in range(len(runner.layers)) if i != component.layer]
                control = Component(rng.choice(candidates or [component.layer]), component.kind)
            controls.append((f"random-{component.name}-{repeat}", control))
    return controls


def summarize(rows, seed=42, bootstrap=500):
    summaries, buckets = [], {}
    for row in rows:
        key = (row["setting"], row["intervention"], row["split"], row["transform"])
        buckets.setdefault(key, []).append(row)
    for key, members in sorted(buckets.items()):
        groups = [r["group_id"] for r in members]
        before = np.array([r["baseline_margin"] for r in members])
        after = np.array([r["margin"] for r in members])
        target = np.array([r["label"] for r in members])
        summaries.append({
            "setting": key[0], "intervention": key[1], "split": key[2], "transform": key[3],
            "component": members[0]["component"], "control_for": members[0].get("control_for"),
            "baseline": classification(members, before), "intervened": classification(members, after),
            "margin_change": bootstrap_mean(after - before, groups, seed, bootstrap),
            "accuracy_change": bootstrap_mean(((after >= 0) == target).astype(float)
                                              - ((before >= 0) == target), groups, seed, bootstrap),
            "by_class": {str(label): bootstrap_mean(
                (after - before)[target == label], [g for g, y in zip(groups, target) if y == label],
                seed, bootstrap) for label in (0, 1)},
        })
    by_original = {(r["setting"], r["intervention"], r["pair_id"], r["source_label"]): r
                   for r in rows if r["transform"] == "original"}
    stability = {}
    for r in rows:
        if r["transform"] == "original":
            continue
        original = by_original[(r["setting"], r["intervention"], r["pair_id"], r["source_label"])]
        difference = (r["margin"] - r["baseline_margin"]) - (original["margin"] - original["baseline_margin"])
        key = (r["setting"], r["intervention"], r["transform"])
        stability.setdefault(key, []).append((difference, r["group_id"]))
    return {"summaries": summaries, "effect_stability": [
        {"setting": key[0], "intervention": key[1], "transform": key[2],
         "transformed_minus_original_effect": bootstrap_mean([v for v, _ in vals], [g for _, g in vals],
                                                              seed, bootstrap)}
        for key, vals in sorted(stability.items())]}


def evaluate(cache, selection_path, output, random_repeats=5, controls=True, patch=False, bootstrap=500):
    if random_repeats < 1:
        raise ValueError("Use at least one random control repeat")
    _, records, manifest = load_cache(cache)
    selection = read_json(selection_path)
    execution_provenance = provenance()
    execution_hash = digest({k: execution_provenance[k] for k in ("source_hash", "versions")})
    if selection["execution_hash"] != execution_hash:
        raise ValueError("Implementation changed after selection; rerun select-interventions")
    if selection["cache_fingerprint"] != manifest["fingerprint"]:
        raise ValueError("Selection and test cache identities differ")
    config = config_from_cache(manifest)
    selected = [Component(c["layer"], c["kind"], tuple(c["heads"])) for c in selection["selected"]]
    samples = [Sample(**r["sample"]) for r in records if r["sample"]["split"] == "test"]
    if not samples:
        raise ValueError("No test samples")
    output = Path(output)
    settings = [("primary", config, "security")]
    if controls:
        settings += [("swapped_answers", replace(config, safe_answer=config.vulnerable_answer,
                                                 vulnerable_answer=config.safe_answer), "security"),
                     ("alternate_prompt", replace(config, prompt="alternate" if config.prompt == "standard"
                                                  else "standard"), "security"),
                     ("auxiliary_loop", config, "loop")]
    results = []
    for setting, setting_config, task in settings:
        runner = Runner(setting_config)
        if setting == "primary" and runner.metadata != manifest["model"]:
            raise ValueError("Loaded model revision differs from extraction")
        interventions = [(c.name, c) for c in selected]
        interventions += random_controls(selected, runner, random_repeats, config.seed)
        active = samples if task == "security" else [s for s in samples if s.transform == "original"]
        encoding = {s.id: runner.encode(s, task)[1] for s in active}
        by_pair = {(s.pair_id, s.transform, s.label): s for s in active}
        donor_vectors = {}
        for index, sample in enumerate(active):
            identity = {"cache": manifest["fingerprint"], "setting": setting,
                        "execution_hash": execution_hash,
                        "task": task, "sample": sample.id, "config": runner.metadata}
            baseline = cached_result(output / "checkpoints", {**identity, "intervention": "baseline"},
                                     lambda: {"margin": runner.margin(encoding[sample.id])})["margin"]
            target = sample.label
            if task == "loop":
                target = int(any(t.kind == "identifier" and t.text in {"for", "while", "do"}
                                 for t in tokenize(sample.code)))
            for name, component in interventions:
                component_dict = component.to_dict()
                component_dict["heads"] = list(component.heads)
                variants = [(name, None)]
                if patch and setting == "primary" and not name.startswith("random-"):
                    opposite = by_pair[(sample.pair_id, sample.transform, 1 - sample.label)]
                    same_class = next((s for s in active if s.pair_id != sample.pair_id
                                       and s.transform == sample.transform and s.label == sample.label), None)
                    variants += [(name + ":self_patch", sample), (name + ":opposite_patch", opposite)]
                    if same_class is not None:
                        variants.append((name + ":same_class_patch", same_class))
                for variant_name, donor in variants:
                    donor_value = None
                    if donor:
                        key = (donor.id, component.name)
                        if key not in donor_vectors:
                            donor_vectors[key] = runner.capture_component(encoding[donor.id], component)
                        donor_value = donor_vectors[key]
                    checkpoint_id = {**identity, "intervention": variant_name, "component": component_dict,
                                     "donor": donor.id if donor else None}
                    margin = cached_result(output / "checkpoints", checkpoint_id, lambda: {
                        "margin": runner.margin(encoding[sample.id], component, donor_value)})["margin"]
                    if variant_name.endswith(":self_patch") and not np.isclose(margin, baseline, atol=1e-5):
                        raise AssertionError(f"Self-patch changed the margin: {sample.id}/{component.name}")
                    results.append({"id": sample.id, "pair_id": sample.pair_id, "group_id": sample.group_id,
                                    "split": sample.split, "transform": sample.transform, "label": target,
                                    "source_label": sample.label, "setting": setting,
                                    "intervention": variant_name, "component": component_dict,
                                    "control_for": name.split("random-", 1)[1].rsplit("-", 1)[0]
                                    if name.startswith("random-") else None,
                                    "donor_id": donor.id if donor else None,
                                    "baseline_margin": baseline, "margin": margin})
            if index % 10 == 0:
                print(f"Interventions ({setting}): {index + 1}/{len(active)}", flush=True)
    write_jsonl(output / "interventions.jsonl", results)
    summary = {"cache_fingerprint": manifest["fingerprint"], "selection": selection,
               "random_repeats": random_repeats, "seed": config.seed,
               "scope": "All held-out test pairs, including initially incorrect predictions",
               "patch_alignment": "last prompt token in each input; never numeric code-token indices",
               **summarize(results, config.seed, bootstrap)}
    atomic_json(output / "interventions.json", summary)
    return {"rows": len(results), "output": str(output / "interventions.json")}
