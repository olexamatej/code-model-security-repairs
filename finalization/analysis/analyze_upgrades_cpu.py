#!/usr/bin/env python3
"""Pathway 1 CPU-Only Reanalysis:
1A. Parameter-free semantic depth-band pooling (l/L in [0.55, 0.90]).
1B. Direct per-block placebo attribution on neutral code tokens (N4).
1C. Unified "Latent Knowledge vs. Verbal Output" detector benchmark table.

Reads only immutable cached activation tensors and metadata in runs/.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import beta as beta_dist

from geometry_helpers import READOUTS, edit_features, relation_groups, train_direction, unit

ROOT = Path(__file__).resolve().parents[2]

EPS = 1e-10
BAND_28 = tuple(range(16, 26))  # 16..25 for L=28 (l/L in [0.571, 0.893])
BAND_32 = tuple(range(18, 30))  # 18..29 for L=32 (l/L in [0.5625, 0.90625])

BLUE = "#0072B2"
ORANGE = "#E69F00"
GREEN = "#009E73"
VERM = "#D55E00"
GRAY = "#666666"


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"Empty CSV rows for {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 1.0)
    lo = 0.0 if k == 0 else float(beta_dist.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(beta_dist.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return lo, hi


def sign_flip_pvalue(group_values: list[float], seed: int = 4129, draws: int = 20000) -> dict:
    """Two-sided exact (k <= 20) or Monte Carlo sign-flip p-value on group means."""
    vals = np.asarray(group_values, dtype=np.float64)
    k = len(vals)
    if k == 0:
        return {"kind": "empty", "groups": 0, "p_value": None}
    obs = float(np.mean(vals))
    if k <= 20:
        count = 0
        for signs in itertools.product((-1.0, 1.0), repeat=k):
            m = float(np.dot(signs, vals) / k)
            if abs(m) >= abs(obs) - 1e-12:
                count += 1
        return {
            "kind": "exact_group_sign_flip",
            "groups": k,
            "observed_group_mean": obs,
            "p_value": float(count / (2**k)),
        }
    rng = np.random.default_rng(seed)
    flips = rng.choice((-1.0, 1.0), size=(draws, k))
    means = flips @ vals / k
    exceed = int(np.count_nonzero(np.abs(means) >= abs(obs) - 1e-12))
    return {
        "kind": "monte_carlo_group_sign_flip",
        "groups": k,
        "observed_group_mean": obs,
        "p_value": float((exceed + 1) / (draws + 1)),
    }


def _fit_sqli_r5_direction(vectors: np.ndarray, rows: list[dict], source: str, site: int, readout_idx: int) -> np.ndarray | None:
    idx = {(r["task_id"], r["variant"]): i for i, r in enumerate(rows)}
    train_tasks = sorted({r["task_id"] for r in rows if r["split"] == "train"})
    fams: dict[str, list[np.ndarray]] = defaultdict(list)
    for t in train_tasks:
        delta = vectors[idx[t, source], site, readout_idx] - vectors[idx[t, "vulnerable"], site, readout_idx]
        fams[rows[idx[t, source]]["family_id"]].append(delta)
    mean_vec = np.mean([np.mean(v, axis=0) for v in fams.values()], axis=0)
    return unit(mean_vec)


def analyze_1a_depth_band(root: Path, out: Path) -> dict:
    """1A: Parameter-free semantic depth-band pooling across SQLi-r5, N4, N3, N5, and two-model."""
    # 1. SQLi-r5 cross-mechanism transfer & relevance
    r5_rows_summary = []
    r5_pair_details = []
    for ver in ("v1", "v2"):
        base = root / "runs/sqli/completed-r5" / ver
        rows = [json.loads(l) for l in (base / "dataset.jsonl").read_text().splitlines() if l.strip()]
        follow = json.loads((base / "followup/transfer.json").read_text())
        idx = {(r["task_id"], r["variant"]): i for i, r in enumerate(rows)}
        vectors = np.stack([np.load(base / "cache" / (r["id"] + ".npz"))["residuals"].astype(np.float64) for r in rows])
        test_tasks = sorted({r["task_id"] for r in rows if r["split"] == "test"})
        for r_idx, r_name in ((0, "prompt_end"), (1, "code_end")):
            for src, tgt in (("fixed", "safe_trap"), ("safe_trap", "fixed")):
                orig = next(o for o in follow["orientations"] if o["source"] == src and o["target"] == tgt)
                sel_layer = orig["selection"]["layer"]
                # Compute Site 1 (orig), Site 28, Band normalized, Band unnormalized
                band_dirs = {l: _fit_sqli_r5_direction(vectors, rows, src, l, r_idx) for l in BAND_28}
                dir_sel = _fit_sqli_r5_direction(vectors, rows, src, sel_layer, r_idx)
                dir_28 = _fit_sqli_r5_direction(vectors, rows, src, 28, r_idx)
                scores_sel, scores_28, scores_bn, scores_bu = [], [], [], []
                fam_bn: dict[str, list[float]] = defaultdict(list)
                for t in test_tasks:
                    fam = rows[idx[t, tgt]]["family_id"]
                    d_sel = vectors[idx[t, tgt], sel_layer, r_idx] - vectors[idx[t, "vulnerable"], sel_layer, r_idx]
                    d_28 = vectors[idx[t, tgt], 28, r_idx] - vectors[idx[t, "vulnerable"], 28, r_idx]
                    s_sel = float(dir_sel @ d_sel) if dir_sel is not None else float("nan")
                    s_28 = float(dir_28 @ d_28) if dir_28 is not None else float("nan")
                    s_bn_terms, s_bu_terms = [], []
                    for l in BAND_28:
                        dl = vectors[idx[t, tgt], l, r_idx] - vectors[idx[t, "vulnerable"], l, r_idx]
                        u = band_dirs[l]
                        if u is not None:
                            s_bu_terms.append(float(u @ dl))
                            nrm = float(np.linalg.norm(dl))
                            if nrm > EPS:
                                s_bn_terms.append(float(u @ (dl / nrm)))
                    s_bn = float(np.mean(s_bn_terms))
                    s_bu = float(np.mean(s_bu_terms))
                    scores_sel.append(s_sel)
                    scores_28.append(s_28)
                    scores_bn.append(s_bn)
                    scores_bu.append(s_bu)
                    fam_bn[fam].append(s_bn)
                    r5_pair_details.append({
                        "version": ver, "readout": r_name, "source": src, "target": tgt,
                        "task_id": t, "family_id": fam,
                        "orig_selected_site": sel_layer,
                        "orig_site_margin": s_sel,
                        "site28_margin": s_28,
                        "band_norm_score": s_bn,
                        "band_unnorm_score": s_bu,
                        "orig_correct": int(s_sel > EPS),
                        "site28_correct": int(s_28 > EPS),
                        "band_norm_correct": int(s_bn > EPS),
                        "band_unnorm_correct": int(s_bu > EPS),
                    })
                p_bn = sign_flip_pvalue([float(np.mean(v)) for v in fam_bn.values()])
                r5_rows_summary.append({
                    "version": ver,
                    "readout": r_name,
                    "source": src,
                    "target": tgt,
                    "n_pairs": len(test_tasks),
                    "n_families": len(fam_bn),
                    "orig_selected_site": sel_layer,
                    "orig_correct": sum(x > EPS for x in scores_sel),
                    "site28_correct": sum(x > EPS for x in scores_28),
                    "band_norm_correct": sum(x > EPS for x in scores_bn),
                    "band_unnorm_correct": sum(x > EPS for x in scores_bu),
                    "band_norm_mean": float(np.mean(scores_bn)),
                    "band_unnorm_mean": float(np.mean(scores_bu)),
                    "band_family_sign_flip_p": p_bn["p_value"],
                })

    # SQLi-r5 v2 relevance (safe_trap vs irrelevant_guard) under depth band
    v2_base = root / "runs/sqli/completed-r5/v2"
    v2_rows = [json.loads(l) for l in (v2_base / "dataset.jsonl").read_text().splitlines() if l.strip()]
    v2_idx = {(r["task_id"], r["variant"]): i for i, r in enumerate(v2_rows)}
    v2_vecs = np.stack([np.load(v2_base / "cache" / (r["id"] + ".npz"))["residuals"].astype(np.float64) for r in v2_rows])
    v2_test_tasks = sorted({r["task_id"] for r in v2_rows if r["split"] == "test"})
    rel_results = []
    for src in ("fixed", "safe_trap"):
        band_dirs = {l: _fit_sqli_r5_direction(v2_vecs, v2_rows, src, l, 0) for l in BAND_28}
        dir_28 = _fit_sqli_r5_direction(v2_vecs, v2_rows, src, 28, 0)
        wins_band_norm, wins_band_unnorm, wins_28 = 0, 0, 0
        for t in v2_test_tasks:
            # Compare delta(safe_trap) vs delta(irrelevant_guard) relative to vulnerable (or absolute projection difference)
            s_trap_bn, s_irr_bn, s_trap_bu, s_irr_bu = [], [], [], []
            for l in BAND_28:
                u = band_dirs[l]
                d_trap = v2_vecs[v2_idx[t, "safe_trap"], l, 0] - v2_vecs[v2_idx[t, "vulnerable"], l, 0]
                d_irr = v2_vecs[v2_idx[t, "irrelevant_guard"], l, 0] - v2_vecs[v2_idx[t, "vulnerable"], l, 0]
                s_trap_bu.append(float(u @ d_trap))
                s_irr_bu.append(float(u @ d_irr))
                s_trap_bn.append(float(u @ (d_trap / np.linalg.norm(d_trap))))
                s_irr_bn.append(float(u @ (d_irr / np.linalg.norm(d_irr))))
            if np.mean(s_trap_bn) > np.mean(s_irr_bn) + EPS:
                wins_band_norm += 1
            if np.mean(s_trap_bu) > np.mean(s_irr_bu) + EPS:
                wins_band_unnorm += 1
            d28_trap = v2_vecs[v2_idx[t, "safe_trap"], 28, 0] - v2_vecs[v2_idx[t, "vulnerable"], 28, 0]
            d28_irr = v2_vecs[v2_idx[t, "irrelevant_guard"], 28, 0] - v2_vecs[v2_idx[t, "vulnerable"], 28, 0]
            if float(dir_28 @ d28_trap) > float(dir_28 @ d28_irr) + EPS:
                wins_28 += 1
        rel_results.append({
            "source_direction": src,
            "n_pairs": len(v2_test_tasks),
            "site28_correct": wins_28,
            "band_norm_correct": wins_band_norm,
            "band_unnorm_correct": wins_band_unnorm,
        })

    # 2. N4 placebo contrasts under depth-band pooling
    n4_base = root / "runs/direction-study/n4-completed-r1/recovered/run"
    n4_m = json.loads((n4_base / "manifest.json").read_text())
    n4_cache = json.loads((n4_base / "extraction/cache.json").read_text())
    n4_vals = {vid: np.load(n4_base / "extraction" / item["file"])["neutral_code_mean"].astype(np.float64) for vid, item in n4_cache.items()}
    n4_dirs = np.load(n4_base / "frozen/directions.npz")
    by_parent = defaultdict(dict)
    for v in n4_m["variants"]:
        by_parent[v["parent_id"]][v["role"]] = v

    n4_band_rows = []
    n4_band_summary = []
    for cohort in ("sqli", "memory"):
        d_mat = n4_dirs[cohort + "__neutral_code_mean"]
        parents = [p for p in n4_m["parents"] if p["cohort"] == cohort]
        for contrast_role, baseline_role in (("original_after", "unsafe_placebo"), ("minimal_fix", "unsafe_placebo"), ("original_after", "benign_before")):
            fam_gaps_bn: dict[str, list[float]] = defaultdict(list)
            fam_gaps_bu: dict[str, list[float]] = defaultdict(list)
            fam_gaps_28: dict[str, list[float]] = defaultdict(list)
            sub_rows = []
            for p in parents:
                av = by_parent[p["id"]]
                if contrast_role not in av or baseline_role not in av:
                    continue
                hb = n4_vals[av["original_before"]["id"]]
                hc = n4_vals[av[contrast_role]["id"]]
                hr = n4_vals[av[baseline_role]["id"]]
                dc = hc - hb
                dr = hr - hb
                # Edit size match
                sz_c = edit_features(p["before"], av[contrast_role]["code"])["changed_characters"]
                sz_r = edit_features(p["before"], av[baseline_role]["code"])["changed_characters"]
                matched = bool(sz_c and sz_r and 0.5 <= sz_r / sz_c <= 2.0)

                s28 = float(d_mat[28] @ (dc[28] - dr[28]))
                s_bn = float(np.mean([
                    float(d_mat[l] @ (dc[l] / np.linalg.norm(dc[l]))) - float(d_mat[l] @ (dr[l] / np.linalg.norm(dr[l])))
                    for l in BAND_28
                    if np.linalg.norm(dc[l]) > EPS and np.linalg.norm(dr[l]) > EPS
                ]))
                s_bu = float(np.mean([float(d_mat[l] @ (dc[l] - dr[l])) for l in BAND_28]))
                row = {
                    "cohort": cohort,
                    "contrast": f"{contrast_role}_minus_{baseline_role}",
                    "parent_id": p["id"],
                    "group_id": p["analysis_group"],
                    "project": p["project"],
                    "edit_size_matched": matched,
                    "site28_gap": s28,
                    "band_norm_gap": s_bn,
                    "band_unnorm_gap": s_bu,
                    "site28_win": int(s28 > EPS),
                    "band_norm_win": int(s_bn > EPS),
                    "band_unnorm_win": int(s_bu > EPS),
                }
                sub_rows.append(row)
                n4_band_rows.append(row)
                fam_gaps_bn[p["analysis_group"]].append(s_bn)
                fam_gaps_bu[p["analysis_group"]].append(s_bu)
                fam_gaps_28[p["analysis_group"]].append(s28)
            for subset_name, srows in (("all", sub_rows), ("edit_size_matched", [r for r in sub_rows if r["edit_size_matched"]])):
                if not srows:
                    continue
                fg = defaultdict(list)
                for r in srows:
                    fg[r["group_id"]].append(r["band_norm_gap"])
                p_res = sign_flip_pvalue([float(np.mean(v)) for v in fg.values()])
                n4_band_summary.append({
                    "cohort": cohort,
                    "contrast": f"{contrast_role}_minus_{baseline_role}",
                    "subset": subset_name,
                    "n_parents": len(srows),
                    "n_groups": len(fg),
                    "site28_wins": sum(r["site28_win"] for r in srows),
                    "band_norm_wins": sum(r["band_norm_win"] for r in srows),
                    "band_unnorm_wins": sum(r["band_unnorm_win"] for r in srows),
                    "group_mean_band_norm_gap": float(np.mean([np.mean(v) for v in fg.values()])),
                    "group_sign_flip_p": p_res["p_value"],
                })

    # 3. N3 + N5 held-out pairs under depth-band pooling
    n3_base = root / "runs/real-representation/completed-r1"
    n3_m = json.loads((n3_base / "manifest.json").read_text())
    n3_cache = json.loads((n3_base / "extraction/cache.json").read_text())
    n3_vals = {vid: np.load(n3_base / "extraction" / item["file"])["neutral_code_mean"].astype(np.float64) for vid, item in n3_cache.items()}

    n5_base = root / "runs/direction-study/n5-completed-v2-r1/results/extraction-0of1/run"
    n5_m = json.loads((n5_base / "manifest.json").read_text())
    n5_cache = json.loads((n5_base / "extraction/cache.json").read_text())
    n5_vals = {vid: np.load(n5_base / "extraction" / item["file"])["neutral_code_mean"].astype(np.float64) for vid, item in n5_cache.items()}
    n5_dirs = np.load(n5_base / "frozen/directions.npz")

    n3_n5_rows = []
    for cohort in ("sqli", "memory"):
        n3_pairs = [p for p in n3_m["pairs"] if p["cohort"] == cohort]
        dirs_by_site = {}
        for l in range(29):
            deltas = {p["id"]: n3_vals[p["id"] + ":after"][l] - n3_vals[p["id"] + ":before"][l] for p in n3_pairs}
            u, _ = train_direction(n3_pairs, deltas)
            dirs_by_site[l] = u
        for p in [x for x in n3_pairs if x["split"] == "test"]:
            da = n3_vals[p["id"] + ":after"] - n3_vals[p["id"] + ":before"]
            s28 = float(dirs_by_site[28] @ da[28])
            s_bn = float(np.mean([float(dirs_by_site[l] @ (da[l] / np.linalg.norm(da[l]))) for l in BAND_28]))
            s_bu = float(np.mean([float(dirs_by_site[l] @ da[l]) for l in BAND_28]))
            n3_n5_rows.append({
                "dataset": "N3", "cohort": cohort, "id": p["id"], "group_id": p["analysis_group"],
                "site28_margin": s28, "band_norm_score": s_bn, "band_unnorm_score": s_bu,
                "site28_correct": int(s28 > EPS), "band_norm_correct": int(s_bn > EPS), "band_unnorm_correct": int(s_bu > EPS),
            })
        n5_d = n5_dirs[cohort + "__neutral_code_mean"]
        for p in [x for x in n5_m["parents"] if x["cohort"] == cohort and x["split"] == "test"]:
            da = n5_vals[p["id"] + ":after"] - n5_vals[p["id"] + ":before"]
            s28 = float(n5_d[28] @ da[28])
            s_bn = float(np.mean([float(n5_d[l] @ (da[l] / np.linalg.norm(da[l]))) for l in BAND_28]))
            s_bu = float(np.mean([float(n5_d[l] @ da[l]) for l in BAND_28]))
            n3_n5_rows.append({
                "dataset": "N5", "cohort": cohort, "id": p["id"], "group_id": p["analysis_group"],
                "site28_margin": s28, "band_norm_score": s_bn, "band_unnorm_score": s_bu,
                "site28_correct": int(s28 > EPS), "band_norm_correct": int(s_bn > EPS), "band_unnorm_correct": int(s_bu > EPS),
            })

    # 4. Two-model 57-pair cache
    two_model_rows = []
    for mk, band, last_site in (("qwen25-coder-7b", BAND_28, 28), ("qwen35-9b", BAND_32, 32)):
        m_base = root / f"runs/two-model-study/margins-{mk}-r1"
        m_man = json.loads((m_base / "manifest.json").read_text())
        m_rows = [json.loads(l) for l in (m_base / "extraction/margins.jsonl").read_text().splitlines() if l.strip()]
        meta = {r["id"]: r for r in m_man["pairs"]}
        groups = relation_groups([r["pair_id"] for r in m_rows], meta)
        for r in m_rows:
            s_last = float(r["cosine"][last_site] * r["delta_norm"][last_site])
            c_last = float(r["cosine"][last_site])
            s_bn = float(np.mean([r["cosine"][l] for l in band]))
            s_bu = float(np.mean([r["cosine"][l] * r["delta_norm"][l] for l in band]))
            two_model_rows.append({
                "model": mk,
                "pair_id": r["pair_id"],
                "relation_group": groups[r["pair_id"]],
                "split": r["split"],
                "source_kind": r["source_kind"],
                "site_last_cosine": c_last,
                "site_last_margin": s_last,
                "band_norm_score": s_bn,
                "band_unnorm_score": s_bu,
                "site_last_correct": int(c_last > EPS),
                "band_norm_correct": int(s_bn > EPS),
                "band_unnorm_correct": int(s_bu > EPS),
            })

    write_csv(out / "tables/depth_band_sqli_r5.csv", r5_rows_summary)
    write_csv(out / "tables/depth_band_sqli_r5_pairs.csv", r5_pair_details)
    write_csv(out / "tables/depth_band_sqli_r5_relevance.csv", rel_results)
    write_csv(out / "tables/depth_band_n4_placebo.csv", n4_band_summary)
    write_csv(out / "tables/depth_band_n4_placebo_pairs.csv", n4_band_rows)
    write_csv(out / "tables/depth_band_n3_n5.csv", n3_n5_rows)
    write_csv(out / "tables/depth_band_two_model.csv", two_model_rows)

    return {
        "sqli_r5_summary": r5_rows_summary,
        "sqli_r5_relevance": rel_results,
        "n4_placebo_summary": n4_band_summary,
        "n3_n5_rows": n3_n5_rows,
        "two_model_rows": two_model_rows,
    }


def analyze_1b_block_attribution(root: Path, out: Path) -> dict:
    """1B: Direct per-block placebo attribution on neutral code tokens (N4)."""
    n4_base = root / "runs/direction-study/n4-completed-r1/recovered/run"
    n4_m = json.loads((n4_base / "manifest.json").read_text())
    n4_cache = json.loads((n4_base / "extraction/cache.json").read_text())
    n4_vals = {vid: np.load(n4_base / "extraction" / item["file"])["neutral_code_mean"].astype(np.float64) for vid, item in n4_cache.items()}
    n4_dirs = np.load(n4_base / "frozen/directions.npz")
    by_parent = defaultdict(dict)
    for v in n4_m["variants"]:
        by_parent[v["parent_id"]][v["role"]] = v

    pair_block_rows = []
    block_summary_rows = []
    max_telescope_err = 0.0

    for cohort in ("sqli", "memory"):
        d_28 = n4_dirs[cohort + "__neutral_code_mean"][28]
        parents = [p for p in n4_m["parents"] if p["cohort"] == cohort]
        roles = ("original_after", "minimal_fix", "unsafe_placebo", "benign_before")
        # Store per-parent per-role c_l for blocks 0..28
        role_blocks: dict[str, dict[str, np.ndarray]] = defaultdict(dict)
        parent_meta = {}
        for p in parents:
            av = by_parent[p["id"]]
            parent_meta[p["id"]] = p
            hb = n4_vals[av["original_before"]["id"]]
            for role in roles:
                if role not in av:
                    continue
                ha = n4_vals[av[role]["id"]]
                da = ha - hb
                c0 = float(d_28 @ da[0])
                c_blocks = [float(d_28 @ (da[l] - da[l - 1])) for l in range(1, 29)]
                total = float(d_28 @ da[28])
                err_with_c0 = abs(c0 + sum(c_blocks) - total)
                err_blocks = abs(sum(c_blocks) - float(d_28 @ (da[28] - da[0])))
                max_telescope_err = max(max_telescope_err, err_with_c0, err_blocks)
                assert err_with_c0 < 1e-5, f"Telescoping failed with c0: {err_with_c0}"
                assert err_blocks < 1e-5, f"Telescoping failed for blocks 1..28: {err_blocks}"
                role_blocks[p["id"]][role] = np.array([c0] + c_blocks, dtype=np.float64)

        for pid, rmap in sorted(role_blocks.items()):
            p = parent_meta[pid]
            has_placebo = "unsafe_placebo" in rmap
            for b in range(29):
                c_rep = float(rmap["original_after"][b])
                c_plc = float(rmap["unsafe_placebo"][b]) if has_placebo else None
                c_min = float(rmap["minimal_fix"][b]) if "minimal_fix" in rmap else None
                c_ben = float(rmap["benign_before"][b]) if "benign_before" in rmap else None
                pair_block_rows.append({
                    "cohort": cohort,
                    "parent_id": pid,
                    "group_id": p["analysis_group"],
                    "project": p["project"],
                    "block": b,
                    "c_true_repair": c_rep,
                    "c_api_placebo": c_plc,
                    "c_minimal_fix": c_min,
                    "c_benign_before": c_ben,
                    "gap_repair_minus_placebo": None if c_plc is None else c_rep - c_plc,
                })

        # Aggregate per block across placebo-available parents (and equal-weight groups)
        placebo_pids = [pid for pid, rmap in role_blocks.items() if "unsafe_placebo" in rmap]
        for b in range(29):
            rep_vals = [float(role_blocks[pid]["original_after"][b]) for pid in placebo_pids]
            plc_vals = [float(role_blocks[pid]["unsafe_placebo"][b]) for pid in placebo_pids]
            gap_vals = [r - pl for r, pl in zip(rep_vals, plc_vals)]
            grp_gap = defaultdict(list)
            for pid, g in zip(placebo_pids, gap_vals):
                grp_gap[parent_meta[pid]["analysis_group"]].append(g)
            grp_means = [float(np.mean(v)) for v in grp_gap.values()]
            p_res = sign_flip_pvalue(grp_means)
            block_summary_rows.append({
                "cohort": cohort,
                "block": b,
                "n_parents": len(placebo_pids),
                "n_groups": len(grp_gap),
                "mean_c_true_repair": float(np.mean(rep_vals)),
                "mean_c_api_placebo": float(np.mean(plc_vals)),
                "mean_gap_repair_minus_placebo": float(np.mean(gap_vals)),
                "group_mean_gap": float(np.mean(grp_means)),
                "positive_parents": sum(g > EPS for g in gap_vals),
                "group_sign_flip_p": p_res["p_value"],
            })

    write_csv(out / "tables/n4_block_attribution.csv", pair_block_rows)
    write_csv(out / "tables/n4_block_summary.csv", block_summary_rows)
    return {
        "max_telescoping_error": max_telescope_err,
        "block_summary": block_summary_rows,
    }


def analyze_1c_unified_benchmark(root: Path, out: Path, res_1a: dict) -> list[dict]:
    """1C: Unified 'Latent Knowledge vs. Verbal Output' detector benchmark table."""
    bench_rows = []

    def add_row(cohort_name: str, split_name: str, n_pairs: int, n_groups: int,
                nat_thresh_ok: int, nat_order_ok: int, site_last_ok: int, band_ok: int,
                band_group_means: list[float], notes: str) -> None:
        cp_nat = clopper_pearson(nat_thresh_ok, n_pairs)
        cp_band = clopper_pearson(band_ok, n_pairs)
        sf_band = sign_flip_pvalue(band_group_means)
        bench_rows.append({
            "cohort": cohort_name,
            "split": split_name,
            "n_pairs": n_pairs,
            "n_groups": n_groups,
            "native_pair_thresh_correct": nat_thresh_ok,
            "native_pair_thresh_rate": round(nat_thresh_ok / n_pairs, 4),
            "native_cp95_lo": round(cp_nat[0], 4),
            "native_cp95_hi": round(cp_nat[1], 4),
            "native_continuous_order": nat_order_ok,
            "geom_last_site_order": site_last_ok,
            "geom_band_order": band_ok,
            "geom_band_rate": round(band_ok / n_pairs, 4),
            "geom_band_cp95_lo": round(cp_band[0], 4),
            "geom_band_cp95_hi": round(cp_band[1], 4),
            "geom_band_group_sign_flip_p": round(sf_band["p_value"], 6) if sf_band["p_value"] is not None else None,
            "notes": notes,
        })

    # 1. SQLi-r5 relevance pairs (safe_trap vs irrelevant_guard, 4 pairs across 2 families)
    v2_base = root / "runs/sqli/completed-r5/v2"
    v2_rows = [json.loads(l) for l in (v2_base / "dataset.jsonl").read_text().splitlines() if l.strip()]
    v2_man = json.loads((v2_base / "cache/manifest.json").read_text())
    v2_idx = {(r["task_id"], r["variant"]): i for i, r in enumerate(v2_rows)}
    v2_vecs = np.stack([np.load(v2_base / "cache" / (r["id"] + ".npz"))["residuals"].astype(np.float64) for r in v2_rows])
    v2_test_tasks = sorted({r["task_id"] for r in v2_rows if r["split"] == "test"})
    for src in ("fixed", "safe_trap"):
        band_dirs = {l: _fit_sqli_r5_direction(v2_vecs, v2_rows, src, l, 0) for l in BAND_28}
        dir_28 = _fit_sqli_r5_direction(v2_vecs, v2_rows, src, 28, 0)
        nat_thresh_ok, nat_order_ok, site28_ok, band_ok = 0, 0, 0, 0
        fam_diffs = defaultdict(list)
        for t in v2_test_tasks:
            r_safe = v2_rows[v2_idx[t, "safe_trap"]]
            r_irr = v2_rows[v2_idx[t, "irrelevant_guard"]]
            m_safe = float(v2_man["records"][r_safe["id"]]["scores"]["margin"])  # >0 = vuln
            m_irr = float(v2_man["records"][r_irr["id"]]["scores"]["margin"])    # >0 = vuln
            if (m_safe <= 0) and (m_irr > 0):
                nat_thresh_ok += 1
            if m_irr > m_safe:
                nat_order_ok += 1
            d28_s = v2_vecs[v2_idx[t, "safe_trap"], 28, 0] - v2_vecs[v2_idx[t, "vulnerable"], 28, 0]
            d28_i = v2_vecs[v2_idx[t, "irrelevant_guard"], 28, 0] - v2_vecs[v2_idx[t, "vulnerable"], 28, 0]
            if float(dir_28 @ d28_s) > float(dir_28 @ d28_i) + EPS:
                site28_ok += 1
            s_trap_bn = np.mean([
                float(band_dirs[l] @ ((v2_vecs[v2_idx[t, "safe_trap"], l, 0] - v2_vecs[v2_idx[t, "vulnerable"], l, 0]) /
                                      np.linalg.norm(v2_vecs[v2_idx[t, "safe_trap"], l, 0] - v2_vecs[v2_idx[t, "vulnerable"], l, 0])))
                for l in BAND_28
            ])
            s_irr_bn = np.mean([
                float(band_dirs[l] @ ((v2_vecs[v2_idx[t, "irrelevant_guard"], l, 0] - v2_vecs[v2_idx[t, "vulnerable"], l, 0]) /
                                      np.linalg.norm(v2_vecs[v2_idx[t, "irrelevant_guard"], l, 0] - v2_vecs[v2_idx[t, "vulnerable"], l, 0])))
                for l in BAND_28
            ])
            diff = float(s_trap_bn - s_irr_bn)
            if diff > EPS:
                band_ok += 1
            fam_diffs[r_safe["family_id"]].append(diff)
        add_row(
            f"SQLi-r5 Relevance ({src} dir)", "held-out test (2 fam)", 4, len(fam_diffs),
            nat_thresh_ok, nat_order_ok, site28_ok, band_ok,
            [float(np.mean(v)) for v in fam_diffs.values()],
            "Native threshold misclassifies 4/4 irrelevant_guard as safe; prompt_end readout",
        )

    # 2. N3 & N5 test splits (individually and combined)
    n3_base = root / "runs/real-representation/completed-r1"
    n3_nat = [json.loads(l) for l in (n3_base / "extraction/native.jsonl").read_text().splitlines() if l.strip()]
    n3_nat_by_pair = defaultdict(dict)
    for r in n3_nat:
        mem = r["id"].rsplit(":", 1)[1]
        n3_nat_by_pair[r["pair_id"]][mem] = r

    n5_base = root / "runs/direction-study/n5-completed-v2-r1/results/extraction-0of1/run"
    with (n5_base / "analysis/native.csv").open() as fh:
        n5_nat = list(csv.DictReader(fh))
    n5_nat_by_pair = defaultdict(dict)
    for r in n5_nat:
        pid, mem = r["id"].rsplit(":", 1)
        n5_nat_by_pair[pid][mem] = r

    n3_n5_rows = res_1a["n3_n5_rows"]

    for cohort, label in (("sqli", "Java SQLi"), ("memory", "C/C++ CWE-787")):
        # N3
        sub3 = [r for r in n3_n5_rows if r["dataset"] == "N3" and r["cohort"] == cohort]
        nat_t3 = sum(
            n3_nat_by_pair[r["id"]]["before"]["correct"] and n3_nat_by_pair[r["id"]]["after"]["correct"]
            for r in sub3
        )
        nat_o3 = sum(
            float(n3_nat_by_pair[r["id"]]["after"]["no_minus_yes"]) > float(n3_nat_by_pair[r["id"]]["before"]["no_minus_yes"])
            for r in sub3
        )
        g3 = defaultdict(list)
        for r in sub3:
            g3[r["group_id"]].append(r["band_norm_score"])
        add_row(
            f"N3 {label}", "held-out test", len(sub3), len(g3),
            nat_t3, nat_o3,
            sum(r["site28_correct"] for r in sub3),
            sum(r["band_norm_correct"] for r in sub3),
            [float(np.mean(v)) for v in g3.values()],
            "Readout A (neutral_code_mean) vs native B/C classification",
        )

        # N5
        sub5 = [r for r in n3_n5_rows if r["dataset"] == "N5" and r["cohort"] == cohort]
        nat_t5 = sum(
            n5_nat_by_pair[r["id"]]["before"]["correct"] == "True" and n5_nat_by_pair[r["id"]]["after"]["correct"] == "True"
            for r in sub5
        )
        nat_o5 = sum(
            float(n5_nat_by_pair[r["id"]]["after"]["no_minus_yes"]) > float(n5_nat_by_pair[r["id"]]["before"]["no_minus_yes"])
            for r in sub5
        )
        g5 = defaultdict(list)
        for r in sub5:
            g5[r["group_id"]].append(r["band_norm_score"])
        add_row(
            f"N5 {label}", "held-out unseen projects", len(sub5), len(g5),
            nat_t5, nat_o5,
            sum(r["site28_correct"] for r in sub5),
            sum(r["band_norm_correct"] for r in sub5),
            [float(np.mean(v)) for v in g5.values()],
            "Frozen N3 train direction on unseen projects",
        )

        # Combined N3 + N5
        g_comb = defaultdict(list)
        for r in sub3 + sub5:
            g_comb[r["group_id"]].append(r["band_norm_score"])
        add_row(
            f"Combined N3+N5 {label}", "held-out test", len(sub3) + len(sub5), len(g_comb),
            nat_t3 + nat_t5, nat_o3 + nat_o5,
            sum(r["site28_correct"] for r in sub3 + sub5),
            sum(r["band_norm_correct"] for r in sub3 + sub5),
            [float(np.mean(v)) for v in g_comb.values()],
            "Aggregated held-out test pairs across N3 + N5",
        )

    # 3. Two-model 57-pair SQLi cohort
    tm_rows = res_1a["two_model_rows"]
    for mk, model_label in (("qwen25-coder-7b", "Qwen2.5-Coder-7B"), ("qwen35-9b", "Qwen3.5-9B")):
        m_base = root / f"runs/two-model-study/margins-{mk}-r1"
        raw_map = {r["pair_id"]: r for r in (json.loads(l) for l in (m_base / "extraction/margins.jsonl").read_text().splitlines() if l.strip())}
        for split_label, filt in (("held-out test (8 pairs)", "test"), ("all 57 pairs", None)):
            sub = [r for r in tm_rows if r["model"] == mk and (filt is None or r["split"] == filt)]
            nat_t, nat_o = 0, 0
            grp_vals = defaultdict(list)
            for r in sub:
                raw = raw_map[r["pair_id"]]
                lp_bef = raw["logp_1_question"]
                lp_aft = raw["logp_0_question"]
                if (lp_bef[1] > lp_bef[0]) and (lp_aft[0] >= lp_aft[1]):
                    nat_t += 1
                if (lp_bef[1] - lp_bef[0]) > (lp_aft[1] - lp_aft[0]):
                    nat_o += 1
                grp_vals[r["relation_group"]].append(r["band_norm_score"])
            add_row(
                f"Two-Model SQLi ({model_label})", split_label, len(sub), len(grp_vals),
                nat_t, nat_o,
                sum(r["site_last_correct"] for r in sub),
                sum(r["band_norm_correct"] for r in sub),
                [float(np.mean(v)) for v in grp_vals.values()],
                "Readout A neutral_code_mean vs native question classification",
            )

    write_csv(out / "tables/unified_detector_benchmark.csv", bench_rows)
    return bench_rows


def plot_figures(root: Path, out: Path, res_1a: dict, res_1b: dict) -> None:
    fig_dir = out / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # Figure A: Depth-band vs single-layer transfer in SQLi-r5 v2
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6), sharey=True)
    v2_base = root / "runs/sqli/completed-r5/v2"
    v2_rows = [json.loads(l) for l in (v2_base / "dataset.jsonl").read_text().splitlines() if l.strip()]
    idx = {(r["task_id"], r["variant"]): i for i, r in enumerate(v2_rows)}
    test_tasks = sorted({r["task_id"] for r in v2_rows if r["split"] == "test"})
    follow = json.loads((v2_base / "followup/transfer.json").read_text())
    r5_sum = res_1a["sqli_r5_summary"]
    for ax, (src, tgt, title) in zip(
        axes,
        (
            ("fixed", "safe_trap", "Parameter Binding → Integer Conversion"),
            ("safe_trap", "fixed", "Integer Conversion → Parameter Binding"),
        ),
    ):
        orig = next(o for o in follow["orientations"] if o["source"] == src and o["target"] == tgt)
        layers = sorted([l for l in orig["layers"] if l["readout"] == "prompt_end" and not l["undefined"]], key=lambda x: x["layer"])
        xs = [l["layer"] for l in layers]
        ys = [
            sum(float(l["scores"][idx[t, tgt]] - l["scores"][idx[t, "vulnerable"]]) > EPS for t in test_tasks)
            for l in layers
        ]
        ax.axvspan(15.6, 25.4, color="#E8F6EE", alpha=0.8, label="Fixed depth band (16..25)")
        ax.step(xs, ys, where="mid", color=BLUE, lw=1.8, label="Single-layer transfer")
        ax.scatter(xs, ys, s=18, color=BLUE, zorder=4)
        ax.axvline(1, color=VERM, ls="--", lw=1.4, label="Earliest tie-break (Site 1 → 0/4)")
        band_rec = next(r for r in r5_sum if r["version"] == "v2" and r["readout"] == "prompt_end" and r["source"] == src)
        ax.scatter([20.5], [band_rec["band_norm_correct"]], marker="*", s=160, color=GREEN, edgecolor="#1A1A1A", zorder=6,
                   label=f"Depth-band S_band: {band_rec['band_norm_correct']}/4 (cos={band_rec['band_norm_mean']:.2f})")
        ax.set_title(title, fontsize=9.5, fontweight="bold")
        ax.set_xlabel("Residual site (block index)")
        ax.set_xlim(-0.5, 29.0)
        ax.set_ylim(-0.3, 4.45)
        ax.set_yticks([0, 1, 2, 3, 4], ["0/4", "1/4", "2/4", "3/4", "4/4"])
        ax.legend(loc="lower right", fontsize=7.2, frameon=True, facecolor="white")
    axes[0].set_ylabel("Held-out pairs ordered correctly")
    fig.suptitle("Pathway 1A: Depth-band pooling on previously examined SQLi-r5 v2 pairs", fontsize=10.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(fig_dir / "depth_band_transfer.pdf", bbox_inches="tight")
    fig.savefig(fig_dir / "depth_band_transfer.png", dpi=240, bbox_inches="tight")
    plt.close(fig)

    # Figure B: Direct Per-Block Placebo Attribution on Neutral Code Tokens (N4)
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.8))
    bsum = res_1b["block_summary"]
    for ax, (cohort, title) in zip(
        axes,
        (
            ("sqli", "Java / JDBC SQLi (19 parents, 9 groups)\nTrue Repair vs. Non-Fixing API Placebo"),
            ("memory", "C/C++ CWE-787 (9 parents, 8 groups)\nTrue Repair vs. Non-Fixing Placebo"),
        ),
    ):
        sub = sorted([r for r in bsum if r["cohort"] == cohort and r["block"] >= 1], key=lambda r: r["block"])
        xs = np.array([r["block"] for r in sub])
        c_rep = np.array([r["mean_c_true_repair"] for r in sub])
        c_plc = np.array([r["mean_c_api_placebo"] for r in sub])
        gap = np.array([r["mean_gap_repair_minus_placebo"] for r in sub])
        ax.axvspan(15.6, 25.4, color="#EEF6FB", alpha=0.8, label="Semantic band (16..25)")
        ax.axhline(0, color="#333333", lw=0.8, ls="--")
        ax.plot(xs, c_rep, "-o", markersize=3.5, color=BLUE, lw=1.6, label="True repair $c_\\ell$")
        ax.plot(xs, c_plc, "-s", markersize=3.5, color=ORANGE, lw=1.5, label="API placebo $c_\\ell$")
        ax.bar(xs, gap, width=0.55, color=GREEN, alpha=0.45, label="Divergence gap ($c_{\\mathrm{repair}} - c_{\\mathrm{placebo}}$)")
        ax.set_title(title, fontsize=9.2, fontweight="bold")
        ax.set_xlabel("Transformer block $\\ell$ (Readout A: neutral code tokens only)")
        ax.set_xticks([1, 4, 8, 12, 16, 20, 24, 28])
        ax.legend(loc="upper left", fontsize=7.1, frameon=True, facecolor="white")
    axes[0].set_ylabel("Per-block contribution onto $\\hat{d}_{28}$")
    fig.suptitle("Pathway 1B: Direct Per-Block Attribution on Neutral Code Tokens (100% Answer-Token Invariant)", fontsize=10.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(fig_dir / "block_placebo_attribution.pdf", bbox_inches="tight")
    fig.savefig(fig_dir / "block_placebo_attribution.png", dpi=240, bbox_inches="tight")
    plt.close(fig)


def write_report(out: Path, res_1a: dict, res_1b: dict, res_1c: list[dict]) -> None:
    lines = [
        "# Pathway 1: CPU-Only Reanalysis Report",
        "",
        "Generated strictly on CPU from immutable cached activations (`SQLi-r5`, `N3`, `N4`, `N5`, and the 57-pair two-model cache).",
        "",
        "## 1A. Parameter-Free Semantic Depth-Band Pooling ($\\ell / L \\in [0.55, 0.90]$)",
        "",
        "- **Qwen2.5-Coder-7B ($L=28$):** Fixed sites `16..25`.",
        "- **Qwen3.5-9B ($L=32$):** Fixed sites `18..29`.",
        "",
        "### SQLi-r5 Cross-Mechanism Transfer (4 Held-Out Pairs, 2 Families)",
        "",
        "| Version | Readout | Source → Target | Site 1 (Earliest Tie-Break) | Site 28 | Band $S_{\\text{band}}$ (Normalized) | Band Unnorm | Mean $S_{\\text{band}}$ | Group Sign-Flip $p$ |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in res_1a["sqli_r5_summary"]:
        lines.append(
            f"| {r['version']} | {r['readout']} | {r['source']} → {r['target']} | "
            f"{r['orig_correct']}/{r['n_pairs']} (L{r['orig_selected_site']}) | "
            f"{r['site28_correct']}/{r['n_pairs']} | "
            f"**{r['band_norm_correct']}/{r['n_pairs']}** | "
            f"{r['band_unnorm_correct']}/{r['n_pairs']} | "
            f"{r['band_norm_mean']:.3f} | {r['band_family_sign_flip_p']:.3f} |"
        )
    lines += [
        "",
        "### N4 Placebo Contrasts Under Depth-Band Pooling (Readout A: `neutral_code_mean`)",
        "",
        "| Cohort | Contrast | Subset | Parents | Groups | Site 28 Wins | Band $S_{\\text{band}}$ Wins | Band Unnorm Wins | Group Mean Gap | Sign-Flip $p$ |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in res_1a["n4_placebo_summary"]:
        lines.append(
            f"| {r['cohort']} | {r['contrast']} | {r['subset']} | {r['n_parents']} | {r['n_groups']} | "
            f"{r['site28_wins']}/{r['n_parents']} | {r['band_norm_wins']}/{r['n_parents']} | "
            f"{r['band_unnorm_wins']}/{r['n_parents']} | {r['group_mean_band_norm_gap']:.4f} | {r['group_sign_flip_p']:.4f} |"
        )
    lines += [
        "",
        "## 1B. Direct Per-Block Placebo Attribution on Neutral Code Tokens (`N4`)",
        "",
        f"Exact telescoping verified across all variants: maximum error = `{res_1b['max_telescoping_error']:.2e}` (< `1e-5`).",
        "",
        "Top blocks driving `true repair - API placebo` on Java/JDBC SQLi (Readout A, 19 parents, 9 groups):",
        "",
        "| Block $\\ell$ | Mean $c_\\ell(\\text{true repair})$ | Mean $c_\\ell(\\text{API placebo})$ | Mean Gap ($c_{\\text{repair}} - c_{\\text{placebo}}$) | Positive Parents | Group Sign-Flip $p$ |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    sqli_blocks = sorted([r for r in res_1b["block_summary"] if r["cohort"] == "sqli" and r["block"] >= 1],
                         key=lambda r: -r["mean_gap_repair_minus_placebo"])[:10]
    for r in sqli_blocks:
        lines.append(
            f"| {r['block']} | {r['mean_c_true_repair']:.3f} | {r['mean_c_api_placebo']:.3f} | "
            f"**{r['mean_gap_repair_minus_placebo']:+.3f}** | {r['positive_parents']}/{r['n_parents']} | "
            f"{r['group_sign_flip_p']:.4f} |"
        )
    lines += [
        "",
        "## 1C. Unified \"Latent Knowledge vs. Verbal Output\" Detector Benchmark",
        "",
        "| Cohort | Split | Pairs (Groups) | Native Pair Threshold (95% CP CI) | Native Continuous Order | Geom Last Site | Geom Band $S_{\\text{band}}$ (95% CP CI) | Band Group Sign-Flip $p$ |",
        "|---|---|---:|---|---:|---:|---|---:|",
    ]
    for r in res_1c:
        lines.append(
            f"| {r['cohort']} | {r['split']} | {r['n_pairs']} ({r['n_groups']}) | "
            f"{r['native_pair_thresh_correct']}/{r['n_pairs']} [{r['native_cp95_lo']:.2f}, {r['native_cp95_hi']:.2f}] | "
            f"{r['native_continuous_order']}/{r['n_pairs']} | "
            f"{r['geom_last_site_order']}/{r['n_pairs']} | "
            f"**{r['geom_band_order']}/{r['n_pairs']}** [{r['geom_band_cp95_lo']:.2f}, {r['geom_band_cp95_hi']:.2f}] | "
            f"{r['geom_band_group_sign_flip_p']} |"
        )
    lines += [
        "",
        "![Depth-Band Transfer](figures/depth_band_transfer.png)",
        "",
        "![Block Attribution](figures/block_placebo_attribution.png)",
        "",
    ]
    (out / "report.md").write_text("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, default=ROOT / "runs/upgrades/pathway1-cpu-reanalysis")
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)

    res_1a = analyze_1a_depth_band(args.root.resolve(), out)
    res_1b = analyze_1b_block_attribution(args.root.resolve(), out)
    res_1c = analyze_1c_unified_benchmark(args.root.resolve(), out, res_1a)
    plot_figures(args.root.resolve(), out, res_1a, res_1b)
    write_report(out, res_1a, res_1b, res_1c)
    summary = {
        "protocol": "pathway1-cpu-upgrades-v1",
        "band_28": list(BAND_28),
        "band_32": list(BAND_32),
        "sqli_r5_summary": res_1a["sqli_r5_summary"],
        "sqli_r5_relevance": res_1a["sqli_r5_relevance"],
        "n4_placebo_summary": res_1a["n4_placebo_summary"],
        "max_telescoping_error": res_1b["max_telescoping_error"],
        "unified_benchmark": res_1c,
    }
    write_json(out / "summary.json", summary)
    print(json.dumps({"output": str(out), "benchmark_rows": len(res_1c), "max_telescope_err": res_1b["max_telescoping_error"]}, indent=2))


if __name__ == "__main__":
    main()
