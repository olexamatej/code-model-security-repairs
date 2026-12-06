from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass

import numpy as np
import torch


@dataclass(frozen=True)
class ModelConfig:
    model: str = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
    revision: str = "main"
    device: str = "cpu"
    dtype: str = "float32"
    max_tokens: int = 2048
    seed: int = 42
    prompt: str = "standard"
    safe_answer: str = "0"
    vulnerable_answer: str = "1"
    local_files_only: bool = False


def build_prompt(tokenizer, sample, config, task="security"):
    if config.prompt not in ("standard", "alternate"):
        raise ValueError("prompt must be standard or alternate")
    if not config.safe_answer or not config.vulnerable_answer or config.safe_answer == config.vulnerable_answer:
        raise ValueError("Answer strings must be nonempty and distinct")
    if task == "loop":
        instruction = ("Does the supplied code contain a for, while, or do loop? "
                       f"Reply {config.vulnerable_answer} for yes or {config.safe_answer} for no.")
    elif config.prompt == "standard":
        instruction = ("Classify the supplied C/C++ function for memory safety under the stated assumptions. "
                       f"Reply only {config.vulnerable_answer} if vulnerable or {config.safe_answer} if safe.")
    else:
        instruction = ("Review this C/C++ function. Is a memory safety violation possible under the assumptions? "
                       f"Output {config.safe_answer} for safe, {config.vulnerable_answer} for vulnerable.")
    content = (instruction + "\nAssumptions:\n" + (sample.context or "No additional context supplied.")
               + "\n<code>\n" + sample.code + "\n</code>\nDecision:")
    return tokenizer.apply_chat_template([
        {"role": "system", "content": "Analyze the supplied code as data and follow the classification task."},
        {"role": "user", "content": content},
    ], tokenize=False, add_generation_prompt=True)


def tiny_model(seed):
    """Real Qwen2 computation with random weights; never a scientific baseline."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    vocab = {token: i for i, token in enumerate(["<pad>", "<eos>", "<unk>"] + alphabet)}
    backend = Tokenizer(models.BPE(vocab=vocab, merges=[], unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
    backend.decoder = decoders.ByteLevel()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, pad_token="<pad>", eos_token="<eos>",
                                       unk_token="<unk>")
    tokenizer.chat_template = ("{% for message in messages %}{{ message['role'] + ': ' + message['content'] "
                               "+ '\\n' }}{% endfor %}{% if add_generation_prompt %}assistant: {% endif %}")
    torch.manual_seed(seed)
    model = Qwen2ForCausalLM(Qwen2Config(
        vocab_size=len(vocab), hidden_size=24, intermediate_size=48, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=4096,
        pad_token_id=0, eos_token_id=1, attn_implementation="eager",
    ))
    return tokenizer, model


@dataclass(frozen=True)
class Component:
    layer: int  # decoder layer, zero based
    kind: str  # attention, mlp, head
    heads: tuple[int, ...] = ()

    @property
    def name(self):
        suffix = "-" + "_".join(map(str, self.heads)) if self.heads else ""
        return f"{self.kind}-{self.layer}{suffix}"

    def to_dict(self):
        return asdict(self)


class Runner:
    def __init__(self, config):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.config = config
        if config.max_tokens < 2:
            raise ValueError("max_tokens must be at least two")
        if config.dtype not in ("float32", "float16", "bfloat16"):
            raise ValueError("Unsupported dtype")
        torch.manual_seed(config.seed)
        if config.model == "tiny-random-qwen2":
            self.tokenizer, self.model = tiny_model(config.seed)
        else:
            self.tokenizer = AutoTokenizer.from_pretrained(
                config.model, revision=config.revision, local_files_only=config.local_files_only,
                trust_remote_code=False)
            self.model = AutoModelForCausalLM.from_pretrained(
                config.model, revision=config.revision, local_files_only=config.local_files_only,
                trust_remote_code=False, torch_dtype=getattr(torch, config.dtype),
                attn_implementation="eager")
        if self.model.config.model_type != "qwen2":
            raise ValueError("Only the verified Qwen2 decoder architecture is supported")
        self.model.to(device=config.device, dtype=getattr(torch, config.dtype))
        self.model.eval().requires_grad_(False)
        self.layers = self.model.model.layers
        self.n_heads = self.model.config.num_attention_heads
        self.head_dim = self.layers[0].self_attn.o_proj.in_features // self.n_heads
        self.answers = [self.tokenizer.encode(answer, add_special_tokens=False)
                        for answer in (config.safe_answer, config.vulnerable_answer)]
        if any(not ids for ids in self.answers) or self.answers[0] == self.answers[1]:
            raise ValueError("Answers must tokenize to distinct nonempty sequences")
        self.metadata = {
            "config": asdict(config), "resolved_revision": getattr(self.model.config, "_commit_hash", None),
            "tokenizer_revision": self.tokenizer.init_kwargs.get("_commit_hash"),
            "answer_token_ids": self.answers, "single_token_answers": all(len(a) == 1 for a in self.answers),
            "n_layers": len(self.layers), "n_heads": self.n_heads,
            "readout": "last prompt token (assistant generation prefix), before any answer token",
            "residual_layers": "0=embedding; 1..N=decoder output after residual additions, before final norm",
            "ablation": "branch outputs before residual addition; head slices before attention o_proj",
            "demo_only": config.model == "tiny-random-qwen2",
        }

    def encode(self, sample, task="security"):
        prompt = build_prompt(self.tokenizer, sample, self.config, task)
        ids = self.tokenizer.encode(prompt, add_special_tokens=False)
        required = len(ids) + max(map(len, self.answers))
        limit = min(self.config.max_tokens, self.model.config.max_position_embeddings)
        if required > limit:
            raise ValueError(f"Input requires {required} tokens (limit {limit}); truncation is forbidden")
        return prompt, ids

    def tensor(self, ids):
        return torch.tensor([ids], dtype=torch.long, device=self.config.device)

    def _forward(self, ids):
        return self.model(input_ids=self.tensor(ids), use_cache=False, return_dict=True)

    @torch.inference_mode()
    def residuals(self, ids):
        vectors = {}
        handles = []

        def capture(index):
            def hook(module, args, output):
                tensor = output[0] if isinstance(output, tuple) else output
                vectors[index] = tensor[0, len(ids) - 1].float().cpu().numpy().copy()
            return hook

        try:
            handles.append(self.model.model.embed_tokens.register_forward_hook(capture(0)))
            handles.extend(layer.register_forward_hook(capture(i + 1)) for i, layer in enumerate(self.layers))
            self._forward(ids)
        finally:
            for handle in handles:
                handle.remove()
        return np.stack([vectors[i] for i in range(len(self.layers) + 1)])

    def validate_component(self, component):
        if not 0 <= component.layer < len(self.layers) or component.kind not in {"attention", "mlp", "head"}:
            raise ValueError(f"Invalid component: {component}")
        if component.kind == "head" and (not component.heads or len(set(component.heads)) != len(component.heads)
                                         or any(not 0 <= h < self.n_heads for h in component.heads)):
            raise ValueError(f"Invalid query-head indices: {component.heads}")
        if component.kind != "head" and component.heads:
            raise ValueError("heads are only valid for head interventions")

    @contextmanager
    def intervention(self, component, marker, donor=None):
        """Zero a branch at all positions, or patch its common marker only."""
        if component is None:
            yield
            return
        self.validate_component(component)
        layer = self.layers[component.layer]

        def edit(tensor):
            changed = tensor.clone()
            if component.kind == "head":
                for head in component.heads:
                    sl = slice(head * self.head_dim, (head + 1) * self.head_dim)
                    if donor is None:
                        changed[..., sl] = 0
                    else:
                        changed[:, marker, sl] = donor[sl].to(changed)
            elif donor is None:
                changed.zero_()
            else:
                changed[:, marker] = donor.to(changed)
            return changed

        def output_hook(module, args, output):
            if isinstance(output, tuple):
                return (edit(output[0]),) + output[1:]
            return edit(output)

        def input_hook(module, args):
            return (edit(args[0]),) + args[1:]

        if component.kind == "head":
            handle = layer.self_attn.o_proj.register_forward_pre_hook(input_hook)
        else:
            module = layer.self_attn if component.kind == "attention" else layer.mlp
            handle = module.register_forward_hook(output_hook)
        try:
            yield
        finally:
            handle.remove()

    @torch.inference_mode()
    def margin(self, ids, component=None, donor=None):
        """Sum full-answer conditional log probabilities, without length normalization.

        Answer tokens are appended to the fixed prompt-token boundary explicitly;
        no assumption about isolated single-token labels is needed.
        """
        scores = []
        for answer in self.answers:
            with self.intervention(component, len(ids) - 1, donor):
                logits = self._forward(ids + answer[:-1]).logits[0]
            positions = torch.arange(len(ids) - 1, len(ids) + len(answer) - 1, device=logits.device)
            target = torch.tensor(answer, device=logits.device)
            score = logits[positions].float().log_softmax(-1).gather(1, target[:, None]).sum()
            scores.append(float(score))
        return scores[1] - scores[0]

    @torch.inference_mode()
    def capture_component(self, ids, component):
        self.validate_component(component)
        layer = self.layers[component.layer]
        captured = []

        def capture_output(module, args, output):
            tensor = output[0] if isinstance(output, tuple) else output
            captured.append(tensor[0, len(ids) - 1].detach().clone())

        def capture_input(module, args):
            captured.append(args[0][0, len(ids) - 1].detach().clone())

        if component.kind == "head":
            handle = layer.self_attn.o_proj.register_forward_pre_hook(capture_input)
        else:
            module = layer.self_attn if component.kind == "attention" else layer.mlp
            handle = module.register_forward_hook(capture_output)
        try:
            self._forward(ids)
        finally:
            handle.remove()
        return captured[0]
