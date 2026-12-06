"""Audit the isolated author environment and raw-program token budget; never load model weights."""

import argparse
import hashlib
import importlib
import importlib.metadata
import importlib.util
import json
import sys
from pathlib import Path

PINS = {
    "torch": "2.10.0+cu128",
    "transformers": "5.3.0",
    "numpy": "2.4.3",
    "scikit-learn": "1.8.0",
    "matplotlib": "3.10.8",
    "cryptography": "49.0.0",
    "javalang": "0.13.0",
}
MODULES = {"scikit-learn": "sklearn", **{p: p for p in PINS if p != "scikit-learn"}}


def audit(prefix, root, checkpoint, output):
    prefix, root, checkpoint = Path(prefix).resolve(), Path(root).resolve(), Path(checkpoint).resolve()
    versions = {}
    for package, expected in PINS.items():
        actual = importlib.metadata.version(package)
        if actual != expected:
            raise ValueError(f"Author requirement mismatch: {package} {actual} != {expected}")
        module = importlib.import_module(MODULES[package])
        path = Path(module.__file__).resolve()
        if prefix not in path.parents:
            raise ValueError("Package leaked from outside isolated author environment: " + str(path))
        versions[package] = {"version": actual, "module_path": str(path)}
    from transformers import AutoConfig, AutoTokenizer

    config = AutoConfig.from_pretrained(checkpoint, local_files_only=True, trust_remote_code=False)
    tokenizer = AutoTokenizer.from_pretrained(
        checkpoint, local_files_only=True, trust_remote_code=False, use_fast=True
    )
    path = root / "external/CrypSteer/scripts/01_extract_hidden_states.py"
    spec = importlib.util.spec_from_file_location("author_extraction", path)
    author = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(author)
    prepared = root / "prepared/programs.jsonl"
    records = [json.loads(l) for l in prepared.read_text().splitlines()]
    expected = json.loads((root / "prepared/preparation.json").read_text())
    if (
        hashlib.sha256(prepared.read_bytes()).hexdigest() != expected["programs_sha256"]
        or len(records) != 640
    ):
        raise ValueError("Prepared author-data identity mismatch")
    counts = []
    for row in records:
        text = author.model_input(row)
        start, end = author.source_body_span(text, row["language"])
        inputs = tokenizer(text, return_offsets_mapping=True, add_special_tokens=True, truncation=False)
        indices = author.body_token_indices(inputs["offset_mapping"], start, end)
        if not indices or len(inputs["input_ids"]) > config.max_position_embeddings:
            raise ValueError("Invalid author body/token budget: " + row["id"])
        counts.append(
            {"id": row["id"], "input_tokens": len(inputs["input_ids"]), "body_tokens": len(indices)}
        )
    value = {
        "passed": True,
        "python": sys.version,
        "versions": versions,
        "programs": 640,
        "programs_sha256": expected["programs_sha256"],
        "checkpoint_revision": checkpoint.name,
        "max_input_tokens": max(r["input_tokens"] for r in counts),
        "context_limit": config.max_position_embeddings,
        "weights_loaded": False,
        "author_script_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "token_budgets": counts,
    }
    Path(output).write_text(json.dumps(value, indent=2) + "\n")
    print(json.dumps({k: v for k, v in value.items() if k != "token_budgets"}, indent=2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--prefix", required=True)
    p.add_argument("--root", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--output", required=True)
    a = p.parse_args()
    audit(a.prefix, a.root, a.checkpoint, a.output)
