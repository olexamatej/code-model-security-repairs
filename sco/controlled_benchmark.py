"""SCO-Control-v1: executable, paired C memory-safety diagnostics.

Templates are authored here, not imported from real vulnerability corpora.
Families are grouping units; instances/renamings are correlated observations.
"""
from __future__ import annotations

import hashlib
import random
from collections import Counter
from pathlib import Path

from .common import Sample, atomic_json, atomic_text, digest, load_samples, write_jsonl
from .prepare_data import validate_witnesses, write_dataset
from .transform_code import transform_dataset


VERSION = "sco-control-v1"
PROTOTYPES = "void *calloc(unsigned long, unsigned long);\nvoid *malloc(unsigned long);\nvoid free(void *);\n"
GUARD = "if (n < 2 || n > 32 || value < 1 || value > 100) return -1;\n"
INDEX_GUARD = "if (index < 0 || (unsigned long)index >= n) return -1;\n"
ALLOCATE = "int *buffer = calloc(n, sizeof(int));\nif (!buffer) return -1;\n"
INITIALIZE = "for (unsigned long j = 0; j < n; ++j) buffer[j] = payload;\n"

WRITE_FAMILIES = (
    "element_boundary", "copy_count", "allocation_units", "interior_pointer",
    "negative_index", "terminator", "strided_index", "checked_value",
)
LIFETIME_FAMILIES = (
    "release_order", "alias_retarget", "conditional_release", "loop_lifetime",
    "helper_release", "pointer_slots", "early_return", "cleared_alias",
)


def write_body(family, vulnerable):
    """Return helper definitions, body, witness index, and patched witness return."""
    if family == "element_boundary":
        op = ">" if vulnerable else ">="
        body = (f"if (index < 0 || (unsigned long)index {op} n) return -1;\n" + ALLOCATE
                + "buffer[index] = payload;\nint result = buffer[index];\nfree(buffer);\nreturn result;")
        return "", body, "n", -1
    if family == "copy_count":
        limit = "n + 1" if vulnerable else "n"
        body = (f"if (index < 0 || (unsigned long)index > {limit}) return -1;\n" + ALLOCATE
                + "for (long j = 0; j < index; ++j) buffer[j] = payload;\n"
                "int result = index > 0 ? buffer[index - 1] : 0;\nfree(buffer);\nreturn result;")
        return "", body, "n+1", -1
    if family == "allocation_units":
        size = "n" if vulnerable else "n * sizeof(int)"
        body = (f"int *buffer = malloc({size});\nif (!buffer) return -1;\n" + INITIALIZE
                + "int result = buffer[n - 1];\nfree(buffer);\nreturn result;")
        return "", body, "0", "payload"
    if family == "interior_pointer":
        limit = "n" if vulnerable else "n - 1"
        body = (f"if (index < 0 || (unsigned long)index >= {limit}) return -1;\n" + ALLOCATE
                + "int *cursor = buffer + 1;\ncursor[index] = payload;\nint result = cursor[index];\n"
                "free(buffer);\nreturn result;")
        return "", body, "n-1", -1
    if family == "negative_index":
        predicate = "index >= (long)n" if vulnerable else "index < 0 || index >= (long)n"
        body = (f"if ({predicate}) return -1;\n" + ALLOCATE
                + "buffer[index] = payload;\nint result = buffer[index];\nfree(buffer);\nreturn result;")
        return "", body, "-1", -1
    if family == "terminator":
        op = ">" if vulnerable else ">="
        body = (f"if (index < 0 || (unsigned long)index {op} n) return -1;\n" + ALLOCATE
                + "for (long j = 0; j < index; ++j) buffer[j] = payload;\nbuffer[index] = 0;\n"
                "int result = index > 0 ? buffer[0] : 0;\nfree(buffer);\nreturn result;")
        return "", body, "n", -1
    if family == "strided_index":
        bound = "(unsigned long)index" if vulnerable else "2 * (unsigned long)index"
        body = (f"if (index < 0 || index > 64 || {bound} >= n) return -1;\n" + ALLOCATE
                + "long position = 2 * index;\nbuffer[position] = payload;\n"
                "int result = buffer[position];\nfree(buffer);\nreturn result;")
        return "", body, "n-1", -1
    if family == "checked_value":
        expression = "index / 2" if vulnerable else "index"
        body = (f"long checked = {expression};\nif (index < 0 || (unsigned long)checked >= n) return -1;\n"
                + ALLOCATE + "buffer[index] = payload;\nint result = buffer[index];\n"
                "free(buffer);\nreturn result;")
        return "", body, "n", -1
    raise ValueError(f"Unknown write family: {family}")


def lifetime_body(family, vulnerable):
    prefix = INDEX_GUARD + ALLOCATE + INITIALIZE
    if family == "release_order":
        sequence = ("free(buffer);\nresult = buffer[index];" if vulnerable
                    else "result = buffer[index];\nfree(buffer);")
        return "", prefix + "int result = 0;\n" + sequence + "\nreturn result;", "payload"
    if family == "alias_retarget":
        target = "buffer" if vulnerable else "replacement"
        body = (prefix + "int *replacement = calloc(n, sizeof(int));\n"
                "if (!replacement) { free(buffer); return -1; }\n"
                "for (unsigned long j = 0; j < n; ++j) replacement[j] = payload;\n"
                "int *view = buffer;\nfree(buffer);\n"
                f"view = {target};\nint result = view[index];\nfree(replacement);\nreturn result;")
        return "", body, "payload"
    if family == "conditional_release":
        flag = "value % 2 == 1" if vulnerable else "value % 2 == 0"
        body = (prefix + "int result = 0;\n"
                f"if ({flag}) {{ free(buffer); result = payload; }}\n"
                "else { result = buffer[index]; free(buffer); return result; }\n"
                "if (value % 2 == 1) result = buffer[index];\nreturn result;")
        # Patched odd branch returns before release; even branch never reads after free.
        return "", body, "payload"
    if family == "loop_lifetime":
        when = "j == 0" if vulnerable else "j == n - 1"
        body = (prefix + "int result = 0;\nfor (unsigned long j = 0; j < n; ++j) {\n"
                f"result += buffer[j];\nif ({when}) free(buffer);\n}}\nreturn result;")
        return "", body, "n*payload"
    if family == "helper_release":
        helper = "void release_storage(int *storage) { free(storage); }\n"
        sequence = ("release_storage(buffer);\nresult = buffer[index];" if vulnerable
                    else "result = buffer[index];\nrelease_storage(buffer);")
        return helper, prefix + "int result = 0;\n" + sequence + "\nreturn result;", "payload"
    if family == "pointer_slots":
        sequence = ("free(slots[0]);\nresult = slots[1][index];" if vulnerable
                    else "result = slots[1][index];\nfree(slots[0]);")
        return "", prefix + "int *slots[2] = {buffer, buffer};\nint result = 0;\n" + sequence + "\nreturn result;", "payload"
    if family == "early_return":
        branch = ("free(buffer); return buffer[index];" if vulnerable
                  else "int result = buffer[index]; free(buffer); return result;")
        body = (prefix + f"if ((unsigned long)index == n - 1) {{ {branch} }}\n"
                "int result = buffer[index];\nfree(buffer);\nreturn result;")
        return "", body, "payload"
    if family == "cleared_alias":
        cleared = "buffer" if vulnerable else "view"
        body = (prefix + "int *view = buffer;\nint result = 0;\nfree(buffer);\n"
                f"{cleared} = 0;\nif (view) result = view[index];\nreturn result;")
        return "", body, 0
    raise ValueError(f"Unknown lifetime family: {family}")


def _evaluate(expression, n, payload):
    # A closed expression vocabulary; never evaluate dataset-provided Python.
    expressions = {"n": n, "n+1": n + 1, "n-1": n - 1, "0": 0, "-1": -1,
                   "payload": payload, "n*payload": n * payload}
    return expressions[expression] if isinstance(expression, str) else expression


def benchmark_samples(seed=42, instances=4):
    if not 1 <= instances <= 16:
        raise ValueError("SCO-Control-v1 supports 1..16 instances per family")
    samples = []
    for cwe, families in (("CWE-787", WRITE_FAMILIES), ("CWE-416", LIFETIME_FAMILIES)):
        order = list(families)
        random.Random(f"{VERSION}:{seed}:{cwe}").shuffle(order)
        splits = {family: "train" if i < 4 else "validation" if i < 6 else "test"
                  for i, family in enumerate(order)}
        for family in families:
            for instance in range(instances):
                n, value, adjustment = 4 + instance, 17 + 2 * instance, instance + 1
                payload = value + adjustment
                pair = f"{VERSION}-{cwe.lower()}-{family}-{instance:02d}"
                for label in (0, 1):
                    if cwe == "CWE-787":
                        helper, body, witness_index, patched = write_body(family, bool(label))
                        witness_index = _evaluate(witness_index, n, payload)
                    else:
                        helper, body, patched = lifetime_body(family, bool(label))
                        witness_index = n - 1
                    code = (PROTOTYPES + helper + "int process(unsigned long n, long index, int value) {\n"
                            + GUARD + f"int payload = value + {adjustment};\n" + body + "\n}\n")
                    # Every label has the same context; source/CWE/witness metadata is never prompted.
                    context = ("Use the C11 LP64 ABI, sizeof(int) == 4. Standard allocation functions have "
                               "their usual contracts. Inputs are n in [0,32], index in [-1,64], "
                               "value in [1,100]. Classify whether any allowed input can violate memory safety. "
                               "Allocation failure is handled; there is no concurrent access.")
                    cases = [{"name": "trigger", "args": [n, witness_index, value],
                              "expected_error": "heap-buffer-overflow" if cwe == "CWE-787" else "heap-use-after-free",
                              "safe_return": _evaluate(patched, n, payload), "triggers": True},
                             {"name": "empty", "args": [0, 0, value], "return": -1, "triggers": False}]
                    if cwe == "CWE-787" and family != "allocation_units":
                        cases.append({"name": "interior", "args": [n, 1, value],
                                      "return": payload, "triggers": False})
                    elif family in ("conditional_release", "early_return"):
                        # A genuine non-triggering path for these lifetime bugs.
                        args = [n, 0, value + 1] if family == "conditional_release" else [n, 0, value]
                        cases.append({"name": "ordinary", "args": args,
                                      "return": args[2] + adjustment, "triggers": False})
                    samples.append(Sample(f"{pair}:{label}", pair, f"{cwe}:{family}", splits[family], label,
                                          code, context=context, metadata={
                                              "source": VERSION, "dataset_version": "1.0.0", "cwes": [cwe],
                                              "family": family, "instance": instance,
                                              "cases": cases, "seed": seed,
                                          }))
    return samples


def build_benchmark(output, seed=42, instances=4, validate=True, compiler="gcc"):
    root = Path(output)
    originals = benchmark_samples(seed, instances)
    write_dataset(originals, root / "originals.jsonl", {"dataset": VERSION, "seed": seed})
    transform_dataset(root / "originals.jsonl", root / "samples.jsonl")
    samples = load_samples(root / "samples.jsonl")
    if len(samples) != 4 * len(originals):
        raise RuntimeError("All benchmark pairs must support all three transformations; inspect the audit")
    for split in ("train", "validation", "test"):
        write_jsonl(root / f"{split}.jsonl", [s.to_dict() for s in samples if s.split == split])
    checks = validate_witnesses(samples, compiler) if validate else None
    if checks:
        atomic_json(root / "validation.json", checks)
        if not checks["passed"]:
            raise RuntimeError(f"Benchmark validation failed: inspect {root / 'validation.json'}")
    counts = Counter((s.split, s.metadata["cwes"][0], s.transform) for s in samples)
    manifest = {
        "name": VERSION, "version": "1.0.0", "seed": seed, "instances_per_family": instances,
        "families": len(WRITE_FAMILIES) + len(LIFETIME_FAMILIES), "pairs": len(originals) // 2,
        "original_samples": len(originals), "total_samples": len(samples),
        "split_policy": "Per CWE: four training, two validation, two test template families; all variants grouped",
        "groups_per_split": {split: len({s.group_id for s in originals if s.split == split})
                             for split in ("train", "validation", "test")},
        "counts": [{"split": key[0], "cwe": key[1], "transform": key[2], "samples": value}
                   for key, value in sorted(counts.items())],
        "content_hash": digest([s.to_dict() for s in samples]),
        "files": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(root.glob("*.jsonl"))},
        "validation": {key: checks[key] for key in ("passed", "checked", "case_runs", "environment")}
        if checks else {"passed": None, "reason": "not requested"},
    }
    atomic_json(root / "manifest.json", manifest)
    atomic_text(root / "README.md", dataset_card(manifest))
    return {"dataset": str(root), "pairs": manifest["pairs"], "samples": len(samples),
            "validated": checks["passed"] if checks else False}


def dataset_card(manifest):
    return f"""# SCO-Control-v1

Author-created synthetic C11 memory-safety diagnostic dataset, version 1.0.0.
No external dataset or model-generated labels are used.

{manifest['pairs']} vulnerable/patched pairs, {manifest['original_samples']} original functions,
{manifest['total_samples']} records with original, rename, format and comment variants.
Two balanced classes within each CWE, split and transformation. Each CWE has eight
template families; each family has {manifest['instances_per_family']} correlated instances.

## Scope

- CWE-787: boundary index, copy length, allocation units, interior pointer,
  signed index, terminator, stride and validation of the wrong value.
- CWE-416: release order, stale alias, conditional release, loop lifetime,
  helper call, pointer slots, early return and clearing the wrong alias.

Definitions: [CWE-787](https://cwe.mitre.org/data/definitions/787.html),
[CWE-416](https://cwe.mitre.org/data/definitions/416.html).
The bounds class describes the observed out-of-bounds write; some cases also have
more specific root causes such as incorrect allocation size.

## Files and use

`originals.jsonl` is the untransformed paired dataset. `samples.jsonl` includes all
variants and works directly with `sco extract-activations`. `train.jsonl`,
`validation.jsonl`, `test.jsonl` contain the same records separated by split.
`manifest.json` records counts and JSONL SHA-256 hashes; `validation.json` records
the actual compiler, flags, platform, every tested case and exact dataset hash.
`*.audit.json` records leakage and transformation checks.

Labels: 0 patched, 1 vulnerable. Samples include the entire translation unit,
including standard-library declarations and any helper function. Context states
the common input domain and ABI, without label/CWE/witness hints. Source IDs,
CWE tags, split, expected values and test cases are audit-only metadata and must
not be added to the prompt.

## Splits

Seed: {manifest['seed']}. Per CWE: four train, two validation, two test families.
Groups per split: {manifest['groups_per_split']}. Every pair, constant variant and
syntactic transformation of a template stays together. No exact token duplicate
may cross splits. Treat a template group as the bootstrap unit.
Different templates can share the same underlying bug mechanism. This is a
template-held-out diagnostic, not a claim of unseen semantic mechanisms, project
generalization or {manifest['pairs']} independent programs.

## Executable labels and transformation checks

Linux LP64, `sizeof(int)==4`, GCC, C11. The harness checks its ABI. All allocations
are bounded by explicit guards and allocation failure is handled. Cases run in
fresh processes with AddressSanitizer and UndefinedBehaviorSanitizer. Vulnerable
trigger cases must produce the expected ASan category, including a WRITE access
for CWE-787; patched trigger cases must return their exact expected result with no
sanitizer finding. Other cases check exact returns on both versions (including
empty inputs and reachable ordinary paths where available).

Every original and transformed function is compiled and runs the same cases.
This validates finite witnesses and preserves observed behavior on those inputs;
it does not prove general equivalence or safety. Allocation-unit bugs are
diagnosed under CWE-787 by their resulting write. Not every vulnerable template
has an ordinary positive input: some have an unconditional lifetime error.

## Reproduce

```bash
python3 -m sco build-dataset --output datasets/sco-control-v1 --seed {manifest['seed']} --instances {manifest['instances_per_family']}
python3 -m sco validate-witnesses --input datasets/sco-control-v1/samples.jsonl --output /tmp/sco-validation.json
```

Deterministic JSONL contents; compiler/platform evidence can vary by environment.
Validation: {manifest['validation']['passed']}. Use a fresh model cache after a
dataset or code change. A matching `configs/control-demo.json` is provided for
testing the pipeline without downloading model weights.

## Limits

Synthetic templates, small numbers of independent groups, artificial input
domains, and possible lexical shortcuts limit scientific conclusions. Compare
TF-IDF and length baselines. These data are useful for pipeline regression,
transformation checks and controlled interventions. Real-world evaluation still
requires separately obtained PrimeVul data; this dataset is not PrimeVul.
"""
