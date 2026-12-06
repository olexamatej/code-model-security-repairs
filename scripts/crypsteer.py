"""Prepare a balanced author-data subset and run unchanged CrypSteer geometry scripts.

No GPU work or model download occurs for `prepare`. Real inference requires `run`.
"""

import argparse
import hashlib
import importlib.metadata
import json
import subprocess
import sys
import time
import zipfile
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = "https://github.com/tianhe-lu/CrypSteer.git"
COMMIT = "ee0adcc69d7bd8d62e6c1cb185b9de4988221388"
UPSTREAM = ROOT / "external/CrypSteer"
LANGUAGES = ("java", "typescript", "csharp", "python")
STRUCTURES = {"variable_inline", "callsite_inline", "variable_helper", "callsite_helper"}


def checkout():
    if not UPSTREAM.exists():
        UPSTREAM.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--no-checkout", REPOSITORY, str(UPSTREAM)], check=True)
        subprocess.run(["git", "-C", str(UPSTREAM), "checkout", "--detach", COMMIT], check=True)
    actual = subprocess.check_output(["git", "-C", str(UPSTREAM), "rev-parse", "HEAD"], text=True).strip()
    if actual != COMMIT:
        raise ValueError(
            "Upstream revision differs from the pinned commit; preserve it and use a fresh checkout"
        )
    if subprocess.check_output(["git", "-C", str(UPSTREAM), "diff", "HEAD", "--"], text=True):
        raise ValueError(
            "Author source has local changes; refusing to call this an unchanged author-code run"
        )


def select(records, per_cell):
    if per_cell < 1 or per_cell > 300:
        raise ValueError("per_cell must be in 1..300")
    selected, groups = defaultdict(set), defaultdict(list)
    ids = set()
    for row in records:
        cell = row["language"], row["misuse_id"]
        original = row["original_id"]
        if original not in selected[cell] and len(selected[cell]) >= per_cell:
            continue
        if row["id"] in ids:
            raise ValueError("Duplicate program ID")
        ids.add(row["id"])
        selected[cell].add(original)
        groups[original].append(row)
    expected = {(language, f"M{i:02d}") for language in LANGUAGES for i in range(1, 11)}
    if set(selected) != expected or any(len(selected[cell]) != per_cell for cell in expected):
        raise ValueError("Need the requested number of complete originals in every one of the 40 cells")
    variants = {(structure, label) for structure in STRUCTURES for label in ("secure", "misuse")}
    for members in groups.values():
        if (
            len(members) != 8
            or {(r["structure"], r["label"]) for r in members} != variants
            or len({(r["language"], r["misuse_id"], r["task_id"]) for r in members}) != 1
        ):
            raise ValueError(
                "Incomplete or inconsistent original; keep all four secure/misuse pairs together"
            )
        for structure in STRUCTURES:
            if len({r["pair_id"] for r in members if r["structure"] == structure}) != 1:
                raise ValueError("Counterparts have different pair IDs")
    return [row for members in groups.values() for row in members]


def prepare(run, per_cell):
    checkout()
    if run.exists():
        raise ValueError("Use a fresh run directory")
    archive = UPSTREAM / "crypsteer_data.zip"
    with zipfile.ZipFile(archive) as data, data.open("data/programs.jsonl") as stream:
        rows = select((json.loads(line) for line in stream), per_cell)
    run.mkdir(parents=True)
    content = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    (run / "programs.jsonl").write_text(content, encoding="utf-8")
    receipt = {
        "repository": REPOSITORY,
        "commit": COMMIT,
        "programs": len(rows),
        "originals": len(rows) // 8,
        "originals_per_cell": per_cell,
        "cells": 40,
        "selection": "first complete originals per language/category cell, author order",
        "programs_sha256": hashlib.sha256(content.encode()).hexdigest(),
        "archive_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
        "full_data": per_cell == 300,
        "model_execution": "not run",
        "scope": "Geometric part of CrypSteer; reduced-data runs do not reproduce published numeric results",
    }
    (run / "preparation.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2))


def run_geometry(run, checkpoint, device):
    checkout()
    receipt = json.loads((run / "preparation.json").read_text())
    data = run / "programs.jsonl"
    if (
        receipt["commit"] != COMMIT
        or hashlib.sha256(data.read_bytes()).hexdigest() != receipt["programs_sha256"]
    ):
        raise ValueError("Prepared source or data identity changed")
    if not checkpoint.is_dir():
        raise ValueError("Supply an existing local checkpoint snapshot directory")
    # Author code has no revision argument. Use an immutable HF snapshot path instead.
    if len(checkpoint.name) != 40 or any(c not in "0123456789abcdef" for c in checkpoint.name):
        raise ValueError("Checkpoint directory must end in the full 40-character snapshot commit SHA")
    output = run / "outputs"
    if output.exists():
        raise ValueError("Author extraction does not resume; use a fresh run for a new attempt")
    config = run / "model.json"
    config.write_text(
        json.dumps(
            {
                "model_name": "qwen_coder",
                "model_path": str(checkpoint),
                "dtype": "bfloat16",
                "trust_remote_code": False,
            },
            indent=2,
        )
    )
    commands = []
    stages = []
    started = time.perf_counter()

    def call(script, *args):
        command = [sys.executable, str(UPSTREAM / "scripts" / script), *map(str, args)]
        commands.append(command)
        stage = {
            "script": script,
            "script_sha256": hashlib.sha256((UPSTREAM / "scripts" / script).read_bytes()).hexdigest(),
            "status": "running",
        }
        stages.append(stage)
        status.write_text(json.dumps({**receipt, "commands": commands, "stages": stages}, indent=2) + "\n")
        step_start = time.perf_counter()
        try:
            completed = subprocess.run(command, cwd=UPSTREAM, check=True)
            stage.update(status="complete", returncode=completed.returncode)
        except subprocess.CalledProcessError as error:
            stage.update(status="failed", returncode=error.returncode)
            raise
        finally:
            stage["seconds"] = time.perf_counter() - step_start
            status.write_text(
                json.dumps({**receipt, "commands": commands, "stages": stages}, indent=2) + "\n"
            )

    receipt.update(
        model_execution="running",
        checkpoint=str(checkpoint),
        checkpoint_revision=checkpoint.name,
        model_config_sha256=hashlib.sha256(config.read_bytes()).hexdigest(),
    )
    status = run / "execution.json"
    receipt["versions"] = {
        name: importlib.metadata.version(name)
        for name in ("torch", "transformers", "numpy", "scikit-learn", "matplotlib", "accelerate")
    }
    receipt["author_source_sha256"] = {
        str(p.relative_to(UPSTREAM)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted((UPSTREAM / "scripts").rglob("*.py"))
    }
    receipt["python"] = sys.version
    try:
        status.write_text(json.dumps(receipt, indent=2) + "\n")
        call(
            "01_extract_hidden_states.py",
            "--data",
            data,
            "--config",
            config,
            "--output-dir",
            output,
            "--device",
            device,
            "--local-files-only",
        )
        model = output / "qwen_coder"
        call("02_construct_repair_vectors.py", "--input-dir", model)
        call("03_probe_layers.py", "--input-dir", model, "--device", device)
        name = (
            ("selected_layer.json" if device == "cuda" else "selected_layer_cpu.json")
            if receipt["full_data"]
            else "selected_layer_subset.json"
        )
        selected = json.loads((model / "layer_probes" / name).read_text())["selected_layer"]
        call("06_analyze_geometry.py", "--input-dir", model, "--layer", selected)
        call("18_plot_geometry.py", "--input-dirs", model)
        receipt.update(model_execution="complete", selected_layer=selected)
    except Exception as error:
        receipt.update(model_execution="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        receipt["commands"] = commands
        receipt["stages"] = stages
        receipt["elapsed_seconds"] = time.perf_counter() - started
        status.write_text(json.dumps(receipt, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "run"))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--per-cell", type=int, default=2, help="2 = 640-program pilot; 300 = full 96,000")
    parser.add_argument("--checkpoint", type=Path, help="Local Qwen2.5-Coder-7B-Instruct snapshot directory")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.run.resolve(), args.per_cell)
    else:
        if args.checkpoint is None:
            parser.error("run requires --checkpoint")
        run_geometry(args.run.resolve(), args.checkpoint.resolve(), args.device)


if __name__ == "__main__":
    main()
