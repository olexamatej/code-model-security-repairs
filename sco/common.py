from __future__ import annotations

import hashlib
import json
import os
import subprocess
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


def digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def atomic_json(path, value):
    atomic_text(path, json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def atomic_text(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as f:
        f.write(value)
        temporary = f.name
    os.replace(temporary, path)


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def write_jsonl(path, rows):
    atomic_text(path, "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in rows))


def provenance():
    import importlib.metadata

    versions = {}
    for package in ("numpy", "torch", "transformers", "scikit-learn", "pycparser"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            pass
    try:
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip())
    except (OSError, subprocess.CalledProcessError):
        revision, dirty = None, None
    # A source hash also distinguishes successive uncommitted implementations.
    source = {p.name: p.read_text() for p in sorted(Path(__file__).parent.glob("*.py"))}
    return {"versions": versions, "git_revision": revision, "git_dirty": dirty, "source_hash": digest(source)}


@dataclass(frozen=True)
class Sample:
    id: str
    pair_id: str
    group_id: str
    split: str
    label: int
    code: str
    transform: str = "original"
    context: str = ""
    metadata: dict = field(default_factory=dict)

    @property
    def base_id(self):
        return f"{self.pair_id}:{self.label}"

    def to_dict(self):
        return asdict(self)


def load_samples(path):
    samples = [Sample(**row) for row in read_jsonl(path)]
    audit_samples(samples)
    return samples


def audit_samples(samples):
    """Reject leakage rather than silently altering official splits."""
    from .transform_code import strip_comments, tokenize

    ids, pairs, key_splits = set(), {}, {}
    group_links = {}

    def check(key, split):
        if key in key_splits and key_splits[key] != split:
            raise ValueError(f"Cross-split leakage: {key} ({key_splits[key]}, {split})")
        key_splits[key] = split

    for s in samples:
        if s.id in ids:
            raise ValueError(f"Duplicate sample ID: {s.id}")
        ids.add(s.id)
        if s.split not in {"train", "validation", "test"} or type(s.label) is not int or s.label not in (0, 1):
            raise ValueError(f"Invalid split/label: {s.id}")
        if not s.code.strip() or not s.pair_id or not s.group_id:
            raise ValueError(f"Missing code/pair/group: {s.id}")
        for key in (f"pair:{s.pair_id}", f"group:{s.group_id}"):
            check(key, s.split)
        # Ignore comments and whitespace for a stronger duplicate audit.
        tokens = [t.text for t in tokenize(strip_comments(s.code)) if t.kind != "space"]
        code_key = "code:" + digest(tokens)
        check(code_key, s.split)
        keys = [code_key, "group:" + s.group_id, "pair:" + s.pair_id]
        for key in ("commit", "cves"):
            values = s.metadata.get(key, [])
            if isinstance(values, str):
                values = [values]
            for value in values:
                if value:
                    full = f"{key}:{value}"
                    check(full, s.split)
                    keys.append(full)
        # Also require related groups to share a bootstrap unit.
        for key in keys:
            if key in group_links and group_links[key] != s.group_id:
                raise ValueError(f"Related samples require a common group_id: {key}")
            group_links[key] = s.group_id
        pair = pairs.setdefault((s.pair_id, s.transform), {})
        if s.label in pair:
            raise ValueError(f"Duplicate pair member: {s.pair_id}/{s.transform}/{s.label}")
        pair[s.label] = s
    for (pair_id, transform), pair in pairs.items():
        if set(pair) != {0, 1}:
            raise ValueError(f"Incomplete pair: {pair_id}/{transform}")
        if pair[0].group_id != pair[1].group_id:
            raise ValueError(f"Pair has different groups: {pair_id}")
        if pair[0].code == pair[1].code:
            raise ValueError(f"Identical code in opposite-label pair: {pair_id}/{transform}")
        if transform != "original":
            for label, s in pair.items():
                original = pairs.get((pair_id, "original"), {}).get(label)
                if original is None or original.context != s.context:
                    raise ValueError(f"Missing/mismatched original: {s.id}")
    return {"samples": len(samples), "pairs": len({s.pair_id for s in samples}),
            "groups": len({s.group_id for s in samples}),
            "splits": {split: sum(s.split == split for s in samples)
                       for split in ("train", "validation", "test")}}
