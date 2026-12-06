from collections import Counter
from dataclasses import replace
from pathlib import Path

import pytest

from sco.common import audit_samples, digest, load_samples, read_json
from sco.controlled_benchmark import benchmark_samples, build_benchmark
from sco.model import ModelConfig, build_prompt
from sco.witnesses import harness


def test_benchmark_is_deterministic_balanced_and_family_disjoint():
    samples = benchmark_samples()
    assert len(samples) == 128
    assert samples == benchmark_samples()
    assert digest([s.to_dict() for s in samples]) != digest([s.to_dict() for s in benchmark_samples(seed=7)])
    assert audit_samples(samples)["groups"] == 16
    family_splits = {}
    for sample in samples:
        family_splits.setdefault(sample.group_id, set()).add(sample.split)
    assert all(len(splits) == 1 for splits in family_splits.values())
    cells = Counter((s.split, s.metadata["cwes"][0], s.label) for s in samples)
    for split in ("train", "validation", "test"):
        for cwe in ("CWE-787", "CWE-416"):
            assert cells[(split, cwe, 0)] == cells[(split, cwe, 1)] > 0


def test_every_label_has_a_witness_and_matching_context():
    samples = benchmark_samples(instances=1)
    for safe, vulnerable in zip(samples[::2], samples[1::2]):
        assert safe.label == 0 and vulnerable.label == 1
        assert safe.context == vulnerable.context
        assert safe.metadata["cases"] == vulnerable.metadata["cases"]
        assert any(case["triggers"] for case in safe.metadata["cases"])
        assert any(not case["triggers"] for case in safe.metadata["cases"])
        for sample in (safe, vulnerable):
            code, cases = harness(sample)
            assert len(cases) >= 2
            assert "_Static_assert" in code


def test_build_emits_all_variants_and_consistent_split_files(tmp_path):
    result = build_benchmark(tmp_path, instances=1, validate=False)
    samples = load_samples(tmp_path / "samples.jsonl")
    assert result["samples"] == 128
    assert {s.transform for s in samples} == {"original", "rename", "format", "comments"}
    assert read_json(tmp_path / "samples.jsonl.audit.json")["skipped"] == []
    ids = []
    for split in ("train", "validation", "test"):
        members = load_samples(tmp_path / f"{split}.jsonl")
        assert all(s.split == split for s in members)
        ids.extend(s.id for s in members)
    assert set(ids) == {s.id for s in samples}
    assert len(ids) == len(samples)


def test_expected_values_change_with_inputs_and_instance():
    samples = [s for s in benchmark_samples() if s.label == 0]
    units = [s for s in samples if s.metadata["family"] == "allocation_units"]
    returns = [s.metadata["cases"][0]["safe_return"] for s in units]
    assert returns == [18, 21, 24, 27]
    cases = next(s for s in samples if s.metadata["family"] == "conditional_release").metadata["cases"]
    assert cases[0]["args"][2] % 2 == 1
    assert cases[2]["args"][2] % 2 == 0


def test_harness_rejects_case_outside_declared_domain():
    sample = benchmark_samples(instances=1)[0]
    cases = [{**sample.metadata["cases"][0], "args": [100, 0, 17]}]
    altered = replace(sample, metadata={**sample.metadata, "cases": cases})
    with pytest.raises(ValueError, match="outside the declared input domain"):
        harness(altered)


def test_benchmark_metadata_never_enters_prompt():
    class Tokenizer:
        def apply_chat_template(self, messages, **kwargs):
            return "\n".join(m["content"] for m in messages)

    sample = benchmark_samples(instances=1)[0]
    text = build_prompt(Tokenizer(), sample, ModelConfig())
    assert "CWE-" not in text and sample.pair_id not in text
    assert "expected_error" not in text and "safe_return" not in text
    assert sample.context in text and sample.code in text


def test_bundled_dataset_hashes_and_validation_match_actual_data():
    import hashlib

    root = Path(__file__).resolve().parents[1] / "datasets/sco-control-v1"
    manifest = read_json(root / "manifest.json")
    samples = load_samples(root / "samples.jsonl")
    assert len(samples) == 512
    assert manifest["content_hash"] == digest([s.to_dict() for s in samples])
    for name, sha in manifest["files"].items():
        assert hashlib.sha256((root / name).read_bytes()).hexdigest() == sha
    evidence = read_json(root / "validation.json")
    assert evidence["passed"] is True
    assert evidence["dataset_hash"] == manifest["content_hash"]
    assert {row["id"] for row in evidence["results"]} == {s.id for s in samples}
    assert all(row["passed"] and all(c["passed"] for c in row["cases"]) for row in evidence["results"])
