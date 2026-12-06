from dataclasses import replace

import pytest
import torch

from sco.common import read_json
from sco.extract_activations import extract, load_cache
from sco.model import ModelConfig
from sco.prepare_data import controlled_samples, write_dataset


def test_shards_resume_and_reject_changed_identity(tmp_path):
    torch.set_num_threads(1)
    config = ModelConfig(model="tiny-random-qwen2")
    samples = controlled_samples(instances=1)[:4]
    source, output = tmp_path / "samples.jsonl", tmp_path / "cache"
    write_dataset(samples, source)
    extract(source, output, config, shard_index=0, num_shards=2)
    with pytest.raises(ValueError, match="Missing extraction shards"):
        load_cache(output)
    extract(source, output, config, shard_index=1, num_shards=2)
    vectors, records, _ = load_cache(output)
    assert vectors.shape == (4, 3, 24)
    assert {r["sample"]["id"] for r in records} == {s.id for s in samples}
    times = {p.name: p.stat().st_mtime_ns for p in output.glob("*.npz")}
    extract(source, output, config, shard_index=0, num_shards=2)
    assert times == {p.name: p.stat().st_mtime_ns for p in output.glob("*.npz")}
    with pytest.raises(ValueError, match="identity changed"):
        extract(source, output, replace(config, seed=99), shard_index=0, num_shards=2)


def test_overlength_variant_excludes_entire_pair(tmp_path):
    torch.set_num_threads(1)
    samples = controlled_samples(instances=1)[:4]
    pair = samples[:2]
    samples += [replace(s, id=s.id + ":comments", transform="comments",
                        code="/* " + "long comment " * 500 + "*/\n" + s.code) for s in pair]
    source, output = tmp_path / "samples.jsonl", tmp_path / "cache"
    write_dataset(samples, source)
    extract(source, output, ModelConfig(model="tiny-random-qwen2"))
    _, rows, _ = load_cache(output)
    assert len(rows) == 2
    assert all(r["sample"]["pair_id"] != pair[0].pair_id for r in rows)
    manifest = read_json(output / "manifest-0000.json")
    assert manifest["input_pairs"] == 2
    assert manifest["accepted_pairs"] == 1
