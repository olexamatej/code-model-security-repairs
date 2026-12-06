from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import numpy as np

from .common import atomic_json, digest, load_samples, provenance, read_json
from .model import ModelConfig, Runner


def artifact_path(directory, sample_id):
    return Path(directory) / (digest(sample_id) + ".npz")


def save_artifact(path, vectors, row):
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as temporary:
        np.savez_compressed(temporary, vectors=vectors.astype(np.float32), metadata=json.dumps(row))
        name = temporary.name
    os.replace(name, path)


def read_artifact(path):
    with np.load(path, allow_pickle=False) as data:
        return data["vectors"].copy(), json.loads(str(data["metadata"]))


def extract(source, output, config, shard_index=0, num_shards=1):
    if num_shards < 1 or not 0 <= shard_index < num_shards:
        raise ValueError("Require 0 <= shard_index < num_shards")
    samples = load_samples(source)
    runner = Runner(config)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / f"manifest-{shard_index:04d}.json"
    # Encode before extraction and exclude the whole original pair if any of its
    # variants exceeds the context window. Coverage is recorded, not truncated.
    encoded, rejected = {}, {}
    for sample in samples:
        try:
            encoded[sample.id] = runner.encode(sample)
        except ValueError as exc:
            rejected[sample.pair_id] = str(exc)
    accepted = [s for s in samples if s.pair_id not in rejected]
    selected = [s for s in accepted if int(digest(s.pair_id), 16) % num_shards == shard_index]
    source_provenance = provenance()
    identity = {"dataset_hash": digest([s.to_dict() for s in samples]), "model": runner.metadata,
                "num_shards": num_shards, "source_hash": source_provenance["source_hash"],
                "library_versions": source_provenance["versions"]}
    fingerprint = digest(identity)
    manifest = {**identity, "fingerprint": fingerprint, "shard_index": shard_index,
                "expected_ids": [s.id for s in selected], "rejected_pairs": rejected,
                "input_pairs": len({s.pair_id for s in samples}),
                "accepted_pairs": len({s.pair_id for s in accepted}), "provenance": source_provenance}
    if manifest_path.exists() and read_json(manifest_path)["fingerprint"] != fingerprint:
        raise ValueError("Cache identity changed; use a new output directory")
    for existing in output.glob("manifest-*.json"):
        if read_json(existing)["fingerprint"] != fingerprint:
            raise ValueError("Other shard has a different cache identity")
    atomic_json(manifest_path, {**manifest, "complete": False})
    for index, sample in enumerate(selected):
        path = artifact_path(output, sample.id)
        if path.exists():
            _, row = read_artifact(path)
            if row.get("fingerprint") != fingerprint or row["sample"] != sample.to_dict():
                raise ValueError(f"Stale cache artifact: {sample.id}")
            continue
        prompt, ids = encoded[sample.id]
        vectors = runner.residuals(ids)
        margin = runner.margin(ids)
        save_artifact(path, vectors, {"sample": sample.to_dict(), "prompt": prompt, "tokens": len(ids),
                                     "margin": margin, "fingerprint": fingerprint})
        if index % 20 == 0:
            print(f"Extracted {index + 1}/{len(selected)} (shard {shard_index})", flush=True)
    atomic_json(manifest_path, {**manifest, "complete": True})
    return {"extracted": len(selected), "rejected_pairs": len(rejected), "cache": str(output)}


def load_cache(directory):
    manifests = [read_json(path) for path in sorted(Path(directory).glob("manifest-*.json"))]
    if not manifests:
        raise ValueError("No activation-cache manifests")
    first = manifests[0]
    if len(manifests) != first["num_shards"] or {m["shard_index"] for m in manifests} != set(range(first["num_shards"])):
        raise ValueError("Missing extraction shards")
    if any(not m["complete"] or m["fingerprint"] != first["fingerprint"] for m in manifests):
        raise ValueError("Incomplete or incompatible cache shards")
    rows, vectors = [], []
    for manifest in manifests:
        for sample_id in manifest["expected_ids"]:
            value, row = read_artifact(artifact_path(directory, sample_id))
            if row["fingerprint"] != first["fingerprint"] or row["sample"]["id"] != sample_id:
                raise ValueError(f"Cache identity mismatch: {sample_id}")
            if not np.isfinite(value).all() or not np.isfinite(row["margin"]):
                raise ValueError(f"Non-finite cache data: {sample_id}")
            rows.append(row)
            vectors.append(value)
    if not rows:
        raise ValueError("No samples fit the context limit")
    return np.stack(vectors), rows, first


def config_from_cache(manifest):
    return ModelConfig(**manifest["model"]["config"])
