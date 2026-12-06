from __future__ import annotations

import random
import re
from dataclasses import replace

from .common import Sample, atomic_json, audit_samples, digest, read_jsonl, write_jsonl
from .transform_code import strip_comments, tokenize


# Each family stays in one split. Constants are instances, not independent families.
FAMILIES = [
    ("guard", "if (i {op} n) return;\na[i] = v;", ">", ">="),
    ("conditional", "if (i {op} n) {{ a[i] = v; }}", "<=", "<"),
    ("reversed_guard", "if (n {op} i) return;\na[i] = v;", "<", "<="),
    ("reversed_condition", "if (n {op} i) {{ a[i] = v; }}", ">=", ">"),
    ("flag", "int allowed = (i {op} n);\nif (allowed) {{ a[i] = v; }}", "<=", "<"),
    ("negated", "if (!(i {op} n)) return;\na[i] = v;", "<=", "<"),
    ("switch", "switch (i {op} n) {{ case 1: a[i] = v; break; default: break; }}", "<=", "<"),
    ("do_guard", "do {{ if (i {op} n) break; a[i] = v; }} while (0);", ">", ">="),
    ("early_else", "if (i {op} n) {{ return; }} else {{ a[i] = v; }}", ">", ">="),
]


def controlled_samples(seed=42, instances=6):
    if instances < 1:
        raise ValueError("instances must be positive")
    order = list(range(len(FAMILIES)))
    random.Random(seed).shuffle(order)
    split_for = {i: "train" if j < 5 else "validation" if j < 7 else "test"
                 for j, i in enumerate(order)}
    samples = []
    for family_index, (family, template, unsafe_op, safe_op) in enumerate(FAMILIES):
        for instance in range(instances):
            n, value = 4 + instance, 17 + instance
            pair_id = f"controlled-{family}-{instance}"
            context = ("a points to an allocated array of n int elements; n > 0; i is an unsigned index. "
                       "The caller may supply i == n. No other memory is accessed concurrently.")
            for label, op in ((0, safe_op), (1, unsafe_op)):
                body = template.format(op=op)
                code = ("void process(int *a, unsigned long n, unsigned long i, int v) {\n"
                        f"if (v != {value}) return;\n{body}\n}}\n")
                samples.append(Sample(f"{pair_id}:{label}", pair_id, f"family-{family}",
                                      split_for[family_index], label, code, context=context,
                                      metadata={"source": "controlled", "family": family,
                                                "cwes": ["CWE-787"], "witness_n": n,
                                                "witness_i": n, "witness_v": value}))
    return samples


def write_dataset(samples, output, extra=None):
    audit = audit_samples(samples)
    write_jsonl(output, [s.to_dict() for s in samples])
    atomic_json(str(output) + ".audit.json", {**audit, **(extra or {})})
    return audit


def values(value):
    if not value:
        return []
    if isinstance(value, (list, tuple)):
        return [str(v) for v in value if v]
    return [str(value)]


def import_primevul(files, output, cwes=None, max_pairs=None, seed=42):
    """Read the official *_paired.jsonl layout (adjacent matched members).

    Never infer pairs just because two functions share a commit. The user supplies
    the official train/valid/test paired files, not the unpaired full release.
    """
    samples = []
    for split, path in files.items():
        rows = read_jsonl(path)
        if len(rows) % 2:
            raise ValueError(f"Odd number of records in paired file: {path}")
        for a, b in zip(rows[::2], rows[1::2]):
            if {a.get("target"), b.get("target")} != {0, 1}:
                raise ValueError("Paired members must have opposite targets")
            commit = a.get("commit_id")
            if not commit or commit != b.get("commit_id"):
                raise ValueError("Adjacent paired records must share a nonempty commit_id")
            vuln = a if a["target"] == 1 else b
            pair_cwes = values(vuln.get("cwe", vuln.get("cwe_id")))
            pair_cves = sorted(set(values(a.get("cve", a.get("cve_id")))
                                   + values(b.get("cve", b.get("cve_id")))))
            pair_id = "primevul-" + digest([commit, sorted([str(a["idx"]), str(b["idx"])])])[:20]
            for row in (a, b):
                samples.append(Sample(f"{pair_id}:{row['target']}", pair_id, pair_id, split,
                                      row["target"], strip_comments(row["func"]), metadata={
                                          "source": "primevul", "source_id": row["idx"],
                                          "commit": str(commit), "cves": pair_cves,
                                          "cwes": pair_cwes, "project": row.get("project") or row.get("repo"),
                                      }))
    # Connected components join related CVEs/commits/duplicates for bootstrap.
    parent = {s.pair_id: s.pair_id for s in samples}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    seen = {}
    for s in samples:
        code_hash = digest([t.text for t in tokenize(s.code) if t.kind != "space"])
        keys = ["code:" + code_hash, "commit:" + s.metadata["commit"]]
        keys += ["cve:" + v for v in s.metadata["cves"]]
        for key in keys:
            if key in seen:
                parent[find(s.pair_id)] = find(seen[key])
            seen[key] = s.pair_id
    samples = [replace(s, group_id=find(s.pair_id)) for s in samples]
    # Audit before selection so filtering cannot hide contamination.
    full_audit = audit_samples(samples)
    hints = {}
    for sample in samples:
        markers = [t.text for t in tokenize(sample.code) if t.kind == "identifier"
                   and re.search(r"(?:^|_)(?:good|bad|vulnerable|patched)(?:$|_)|CWE_?\d+", t.text, re.I)]
        if markers:
            hints.setdefault(sample.pair_id, []).extend(markers)
    samples = [s for s in samples if s.pair_id not in hints]
    if cwes:
        samples = [s for s in samples if set(cwes) & set(s.metadata["cwes"])]
    if max_pairs is not None:
        if max_pairs < 1:
            raise ValueError("max_pairs must be positive")
        keep = set()
        for split in files:
            candidates = sorted({s.pair_id for s in samples if s.split == split})
            random.Random(seed).shuffle(candidates)
            keep.update(candidates[:max_pairs])
        samples = [s for s in samples if s.pair_id in keep]
    if not samples:
        raise ValueError("No pairs match the requested selection")
    return write_dataset(samples, output, {"full_input_audit": full_audit, "seed": seed,
                                           "class_hint_filtered_pairs": hints,
                                           "cwe_filter": cwes, "max_pairs_per_split": max_pairs})


def validate_witnesses(samples, compiler="gcc"):
    from .witnesses import validate

    return validate(samples, compiler)
