from dataclasses import replace

import numpy as np
import pytest
import torch

from sco.model import Component, ModelConfig, Runner, build_prompt
from sco.prepare_data import controlled_samples


@pytest.fixture(scope="module")
def runner():
    torch.set_num_threads(1)
    return Runner(ModelConfig(model="tiny-random-qwen2"))


def test_prompt_excludes_audit_metadata_and_label(runner):
    sample = controlled_samples(instances=1)[0]
    altered = replace(sample, label=1 - sample.label, metadata={"cve": "SECRET_CVE", "commit": "SECRET_COMMIT"})
    prompt = build_prompt(runner.tokenizer, sample, runner.config)
    assert prompt == build_prompt(runner.tokenizer, altered, runner.config)
    assert "SECRET" not in prompt


def test_no_silent_truncation(runner):
    sample = replace(controlled_samples(instances=1)[0], code="int a;\n" * 1000)
    with pytest.raises(ValueError, match="truncation is forbidden"):
        runner.encode(sample)


def test_residual_hook_indexing_and_pre_final_norm(runner):
    ids = runner.tokenizer.encode("some code", add_special_tokens=False)
    residuals = runner.residuals(ids)
    assert residuals.shape == (3, 24)
    with torch.no_grad():
        embedded = runner.model.model.embed_tokens(runner.tensor(ids))[0, -1].numpy()
        final = runner.model.model(input_ids=runner.tensor(ids), use_cache=False).last_hidden_state[0, -1]
        normalized = runner.model.model.norm(torch.from_numpy(residuals[-1]))
    np.testing.assert_allclose(residuals[0], embedded)
    torch.testing.assert_close(normalized, final)


@pytest.mark.parametrize("component", [Component(0, "attention"), Component(1, "mlp"), Component(0, "head", (1, 3))])
def test_self_patch_exact_and_ablation_changes_live_computation(runner, component):
    ids = runner.tokenizer.encode("A short classification input", add_special_tokens=False)
    before = runner.margin(ids)
    donor = runner.capture_component(ids, component)
    assert runner.margin(ids, component, donor) == pytest.approx(before, abs=1e-6)
    assert abs(runner.margin(ids, component) - before) > 1e-7
    assert runner.margin(ids) == pytest.approx(before, abs=1e-7)


def test_hook_is_removed_after_exception(runner):
    module = runner.layers[0].mlp
    count = len(module._forward_hooks)
    with pytest.raises(RuntimeError):
        with runner.intervention(Component(0, "mlp"), 0):
            raise RuntimeError("synthetic failure")
    assert len(module._forward_hooks) == count


def test_zero_attention_preserves_residual_bypass(runner):
    ids = runner.tokenizer.encode("test residual bypass", add_special_tokens=False)
    layer = runner.layers[0]
    before_mlp = []
    before_layer = []
    handles = [layer.register_forward_pre_hook(lambda m, args, kwargs: before_layer.append(
                                                   (args[0] if args else kwargs["hidden_states"]).clone()),
                                               with_kwargs=True),
               layer.post_attention_layernorm.register_forward_pre_hook(lambda m, args: before_mlp.append(args[0].clone()))]
    try:
        with torch.no_grad(), runner.intervention(Component(0, "attention"), len(ids) - 1):
            runner._forward(ids)
    finally:
        for handle in handles:
            handle.remove()
    torch.testing.assert_close(before_layer[0], before_mlp[0])


def test_multitoken_answers_use_full_conditional_likelihood():
    config = ModelConfig(model="tiny-random-qwen2", safe_answer="safe", vulnerable_answer="unsafe")
    runner = Runner(config)
    ids = runner.tokenizer.encode("Classify:", add_special_tokens=False)
    scores = []
    with torch.no_grad():
        for answer in runner.answers:
            score = 0.0
            for index, token in enumerate(answer):
                logits = runner._forward(ids + answer[:index]).logits[0, -1].float()
                score += float(logits.log_softmax(-1)[token])
            scores.append(score)
    assert runner.margin(ids) == pytest.approx(scores[1] - scores[0], abs=5e-6)
    swapped = Runner(replace(config, safe_answer=config.vulnerable_answer, vulnerable_answer=config.safe_answer))
    assert swapped.margin(ids) == pytest.approx(-runner.margin(ids), abs=1e-6)
