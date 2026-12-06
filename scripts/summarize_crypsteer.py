"""Audit a completed reduced author run and explain the author's saved geometry; CPU only."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np


def checksum(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def jsonl(path):
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]


def summarize(run, author, output):
    run, author, output = Path(run).resolve(), Path(author).resolve(), Path(output).resolve()
    if output == run or run in output.parents:
        raise ValueError("Summary output must be outside original run")
    execution = json.loads((run / "execution.json").read_text())
    if execution["model_execution"] != "complete":
        raise ValueError("Author run is not complete")
    if [s["script"][:2] for s in execution["stages"]] != ["01", "02", "03", "06", "18"]:
        raise ValueError("Unexpected author stages")
    if not all(s["status"] == "complete" and s["returncode"] == 0 for s in execution["stages"]):
        raise ValueError("Incomplete author stage")
    for name, expected in execution["author_source_sha256"].items():
        if checksum(author / name) != expected:
            raise ValueError("Author source hash changed: " + name)
    if checksum(run / "programs.jsonl") != execution["programs_sha256"]:
        raise ValueError("Author data changed")
    rows = jsonl(run / "programs.jsonl")
    if len(rows) != 640 or len({r["original_id"] for r in rows}) != 80:
        raise ValueError("Unexpected subset size")
    root = run / "outputs/qwen_coder"
    index = jsonl(root / "program_index.jsonl")
    originals = jsonl(root / "repair_vectors/d_index.jsonl")
    delta_index = jsonl(root / "repair_vectors/delta_index.jsonl")
    if len(index) != 640 or len(originals) != 80 or len(delta_index) != 320:
        raise ValueError("Incomplete index")
    if {r["id"] for r in rows} != {r["id"] for r in index}:
        raise ValueError("Extraction index differs from prepared programs")
    cells = Counter((r["language"], r["misuse_id"]) for r in originals)
    if len(cells) != 40 or set(cells.values()) != {2}:
        raise ValueError("Unbalanced author cells")
    paths = sorted((root / "program_representations").glob("layer_*.npy"))
    if [p.stem for p in paths] != [f"layer_{i:02d}" for i in range(28)]:
        raise ValueError("Missing layers")
    secure = np.array([r["secure_row"] for r in delta_index])
    misuse = np.array([r["misuse_row"] for r in delta_index])
    for layer, path in enumerate(paths):
        h = np.load(path, mmap_mode="r", allow_pickle=False)
        delta = np.load(root / "repair_vectors/delta" / path.name, mmap_mode="r", allow_pickle=False)
        d = np.load(root / "repair_vectors/d" / path.name, mmap_mode="r", allow_pickle=False)
        if h.shape != (640, 3584) or delta.shape != (320, 3584) or d.shape != (80, 3584):
            raise ValueError("Bad vector shape")
        if any(a.dtype != np.float32 or not np.isfinite(a).all() for a in (h, delta, d)):
            raise ValueError("Invalid vector dtype/values")
        if not np.allclose(delta, h[secure] - h[misuse], atol=1e-6, rtol=1e-6):
            raise ValueError("Repair sign/pair mismatch")
        expected = np.stack([delta[r["pair_rows"]].mean(axis=0) for r in originals])
        if not np.allclose(d, expected, atol=1e-6, rtol=1e-6):
            raise ValueError("Structural repair mean mismatch")
    selected = json.loads((root / "layer_probes/selected_layer_subset.json").read_text())
    if selected["selected_layer"] != execution["selected_layer"]:
        raise ValueError("Selection mismatch")
    scores = list(csv.DictReader((root / "layer_probes/layer_scores.csv").open()))
    winner = max(scores, key=lambda r: (float(r["joint_auroc"]), -int(r["layer"])))
    if int(winner["layer"]) != selected["selected_layer"]:
        raise ValueError("Author selection rule changed")
    summary = json.loads((root / "geometry/summary.json").read_text())
    with np.load(root / "geometry/geometry.npz", allow_pickle=False) as arrays:
        cosine = arrays["cosine"]
        norms = arrays["norm_ratio"]
    if (
        cosine.shape != (40, 40)
        or not np.isfinite(cosine).all()
        or not np.allclose(cosine, cosine.T, atol=1e-6)
    ):
        raise ValueError("Invalid geometry matrix")
    if norms.shape != (40, 40) or not np.isfinite(norms).all() or (norms <= 0).any():
        raise ValueError("Invalid norm ratios")
    ledger = {str(p.relative_to(run)): checksum(p) for p in sorted(run.rglob("*")) if p.is_file()}
    value = {
        "passed": True,
        "programs": 640,
        "originals": 80,
        "cells": 40,
        "distinct_language_category_tasks": len(
            {(r["language"], r["misuse_id"], r["task_id"]) for r in rows}
        ),
        "author_commit": execution["commit"],
        "checkpoint_revision": execution["checkpoint_revision"],
        "versions": execution["versions"],
        "selected": selected,
        "geometry": summary,
        "stages": execution["stages"],
        "elapsed_seconds": execution["elapsed_seconds"],
        "repair_sign_and_structural_means_verified": True,
        "source_hashes_verified": True,
        "files": ledger,
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "audit.json").write_text(json.dumps(value, indent=2) + "\n")
    paper = {
        "same_category_across_languages_cosine": 0.694,
        "different_categories_within_language_cosine": 0.118,
        "retrieval_correct": 38,
        "retrieval_total": 40,
        "max_min_mean_original_norm_ratio": 14.3,
    }
    lines = [
        "# Malá replikácia autorského CrypSteer",
        "",
        (
            "Autorský geometrický tok 01 → 02 → 03 → 06 → 18 je dokončený. "
            "Ide o 640-programový výber, nie reprodukciu publikovaných čísel z 96 000 programov. Autorské skripty zostali nezmenené."
        ),
        "",
        (
            f"Commit: `{execution['commit']}`. Qwen2.5-Coder-7B-Instruct, revízia `{execution['checkpoint_revision']}`. "
            "Samostatné prostredie s autorskými verziami; úplný zoznam je v audit.json."
        ),
        "",
        (
            f"640 programov, 80 pôvodných skupín, 40 buniek a dve skupiny v bunke. Všetky štyri štruktúrne secure/misuse páry zostali spolu. "
            f"Výber berie prvé skupiny v autorskom poradí; má {value['distinct_language_category_tasks']} rôznych (jazyk, kategória, task_id) kombinácií. Nie je náhodným reprezentatívnym výberom."
        ),
        "",
        (
            f"Zvolená vrstva: **{selected['selected_layer']}** v autorskom nulovom číslovaní. Joint AUROC={selected['joint_auroc']:.6f}; "
            f"nekonvergované fity={selected['nonconverged_fits']} z {len(scores) * 14}. Sondy a výber vrstvy sú autorský postup, nie nový náš klasifikátor."
        ),
        "",
        "| Metrika | Náš malý výber | Publikovaný Qwen-Coder (plný súbor) |",
        "|---|---|---|",
    ]
    for key, title in (
        ("same_category_across_languages_cosine", "Rovnaká kategória, iný jazyk"),
        ("different_categories_within_language_cosine", "Rôzne kategórie, rovnaký jazyk"),
        ("max_min_mean_original_norm_ratio", "Pomer max/min priemerných pôvodných noriem"),
    ):
        lines.append(f"| {title} | {summary[key]:.6f} | {paper[key]} |")
    lines.append(
        f"| Kategóriový retrieval z iných jazykov | {summary['retrieval_correct']}/{summary['retrieval_total']} | 38/40 |"
    )
    same = summary["same_category_across_languages_cosine"]
    different = summary["different_categories_within_language_cosine"]
    lines += [
        "",
        (
            "Publikované porovnanie: [Lu et al., tabuľka 2](https://arxiv.org/html/2610.25133#S3.T2). "
            "Veľkosť dát a prípadne zvolená vrstva sa líšia. Nevyžadujeme zhodu týchto čísel."
        ),
        "",
        (
            "Vidíme rovnaký kvalitatívny vzor: kategória opravy sa prenáša medzi jazykmi výraznejšie než smer medzi rôznymi kategóriami jedného jazyka."
            if same > different
            else "Malý výber nepotvrdil očakávané silnejšie zarovnanie rovnakej kategórie naprieč jazykmi. Najprv treba preskúmať zloženie výberu a zvolenú vrstvu; zdroj, pairing a pooling boli overené podľa autorského toku."
        ),
        "",
        "Časy autorských krokov:",
        "",
        "| Krok | Sekundy |",
        "|---|---:|",
    ]
    for stage in execution["stages"]:
        lines.append(f"| {stage['script']} | {stage['seconds']:.2f} |")
    lines += [
        "",
        "## Overenie a hranice",
        "",
        (
            "Audit overil všetkých 28 vrstiev, 640 riadkov na vrstvu, 320 rozdielov secure − misuse, "
            "80 priemerov štyroch štruktúrnych opráv, výber vrstvy podľa autorského maxima a hashe všetkých výstupov. "
            "Priemerujeme autorské body-token aktivácie, bez SQLi klasifikačného promptu. Hidden-state kontrakt autorov nepreznačujeme na naše SQLi pre-norm hooky."
        ),
        "",
        (
            "Steering a generovanie, spoločný PCA smer z kroku 04, veľký dataset a obvody nie sú súčasťou replikácie. "
            "SQLi štúdia pridáva geometriu a párové poradie s odlišným readoutom; nejde o izolovanú zmenu iba domény. "
            "Malý výber, málo pôvodných skupín na bunku a autorský výber vrstvy obmedzujú zovšeobecnenie."
        ),
        "",
    ]
    (output / "report.md").write_text("\n".join(lines))
    return {
        "report": str(output / "report.md"),
        "selected_layer": selected["selected_layer"],
        "geometry": summary,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--author", type=Path, default=Path("external/CrypSteer"))
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    print(json.dumps(summarize(a.run, a.author, a.output), indent=2))
