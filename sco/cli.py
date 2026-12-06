from __future__ import annotations

import argparse
import json
from pathlib import Path

from .common import atomic_json, load_samples, read_json
from .model import ModelConfig


def parser():
    root = argparse.ArgumentParser(description="Vulnerability probes and causal experiments")
    sub = root.add_subparsers(dest="command", required=True)
    benchmark = sub.add_parser("build-dataset", help="Build and validate the bundled SCO-Control-v1 dataset")
    benchmark.add_argument("--output", default="datasets/sco-control-v1")
    benchmark.add_argument("--seed", type=int, default=42)
    benchmark.add_argument("--instances", type=int, default=4)
    benchmark.add_argument("--compiler", default="gcc")
    benchmark.add_argument("--no-validate", action="store_true", help="Development only: omit executable checks")
    prepare = sub.add_parser("prepare-data")
    prepare.add_argument("--source", choices=["controlled", "primevul"], default="controlled")
    prepare.add_argument("--output", required=True)
    prepare.add_argument("--instances", type=int, default=6)
    prepare.add_argument("--seed", type=int, default=42)
    for split in ("train", "validation", "test"):
        prepare.add_argument(f"--{split}", help="Official PrimeVul paired JSONL")
    prepare.add_argument("--cwe", action="append")
    prepare.add_argument("--max-pairs-per-split", type=int)
    transform = sub.add_parser("transform-code")
    transform.add_argument("--input", required=True)
    transform.add_argument("--output", required=True)
    witness = sub.add_parser("validate-witnesses")
    witness.add_argument("--input", required=True)
    witness.add_argument("--output", required=True)
    witness.add_argument("--compiler", default="gcc")
    extract = sub.add_parser("extract-activations")
    extract.add_argument("--input", required=True)
    extract.add_argument("--output", required=True)
    extract.add_argument("--config", required=True, help="JSON ModelConfig")
    extract.add_argument("--shard-index", type=int, default=0)
    extract.add_argument("--num-shards", type=int, default=1)
    train = sub.add_parser("train-probes")
    train.add_argument("--cache", required=True)
    train.add_argument("--output", required=True)
    train.add_argument("--cs", nargs="+", type=float, default=[.01, .1, 1., 10.])
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--bootstrap", type=int, default=500)
    robust = sub.add_parser("evaluate-robustness")
    robust.add_argument("--run", required=True)
    robust.add_argument("--cache")
    robust.add_argument("--seed", type=int, default=42)
    robust.add_argument("--bootstrap", type=int, default=500)
    select = sub.add_parser("select-interventions")
    select.add_argument("--cache", required=True)
    select.add_argument("--output", required=True)
    select.add_argument("--top-k", type=int, default=2)
    select.add_argument("--head-sweep", action="store_true")
    intervene = sub.add_parser("intervene")
    intervene.add_argument("--cache", required=True)
    intervene.add_argument("--selection", required=True)
    intervene.add_argument("--output", required=True)
    intervene.add_argument("--random-repeats", type=int, default=5)
    intervene.add_argument("--no-controls", action="store_true")
    intervene.add_argument("--patch", action="store_true")
    intervene.add_argument("--bootstrap", type=int, default=500)
    report = sub.add_parser("make-report")
    report.add_argument("--run", required=True)
    report.add_argument("--interventions")
    demo = sub.add_parser("demo", help="Offline smoke test with a tiny randomly initialized Qwen2")
    demo.add_argument("--output", default="runs/demo")
    demo.add_argument("--witnesses", action="store_true")
    demo.add_argument("--threads", type=int, default=1)
    return root


def demo(output, witnesses=False, threads=1):
    import torch

    from .evaluate_robustness import evaluate as robustness
    from .extract_activations import extract
    from .intervene import evaluate as intervene, select
    from .make_report import make_report
    from .prepare_data import controlled_samples, validate_witnesses, write_dataset
    from .train_probes import train
    from .transform_code import transform_dataset

    torch.set_num_threads(threads)
    output = Path(output)
    write_dataset(controlled_samples(instances=2), output / "originals.jsonl")
    transform_dataset(output / "originals.jsonl", output / "samples.jsonl")
    if witnesses:
        check = validate_witnesses(load_samples(output / "samples.jsonl"))
        atomic_json(output / "witnesses.json", check)
        if not check["passed"]:
            raise RuntimeError("Controlled witnesses failed; inspect witnesses.json")
    extract(output / "samples.jsonl", output / "cache", ModelConfig(model="tiny-random-qwen2"))
    train(output / "cache", output, cs=(.1, 1.), bootstrap=100)
    robustness(output, output / "cache", bootstrap=100)
    select(output / "cache", output / "causal", top_k=1, head_sweep=True)
    intervene(output / "cache", output / "causal/selection.json", output / "causal",
              random_repeats=2, controls=True, patch=True, bootstrap=100)
    return make_report(output, output / "causal")


def main(argv=None):
    root = parser()
    args = root.parse_args(argv)
    if args.command == "build-dataset":
        from .controlled_benchmark import build_benchmark
        result = build_benchmark(args.output, args.seed, args.instances, not args.no_validate, args.compiler)
    elif args.command == "prepare-data":
        from .prepare_data import controlled_samples, import_primevul, write_dataset
        if args.source == "controlled":
            result = write_dataset(controlled_samples(args.seed, args.instances), args.output)
        else:
            if not all((args.train, args.validation, args.test)):
                root.error("PrimeVul requires --train, --validation and --test paired files")
            result = import_primevul({"train": args.train, "validation": args.validation, "test": args.test},
                                    args.output, args.cwe, args.max_pairs_per_split, args.seed)
    elif args.command == "transform-code":
        from .transform_code import transform_dataset
        result = transform_dataset(args.input, args.output)
    elif args.command == "validate-witnesses":
        from .prepare_data import validate_witnesses
        result = validate_witnesses(load_samples(args.input), args.compiler)
        atomic_json(args.output, result)
        if not result["passed"]:
            raise SystemExit("Witness validation failed; see " + args.output)
    elif args.command == "extract-activations":
        from .extract_activations import extract
        result = extract(args.input, args.output, ModelConfig(**read_json(args.config)),
                         args.shard_index, args.num_shards)
    elif args.command == "train-probes":
        from .train_probes import train
        result = train(args.cache, args.output, args.cs, args.seed, args.bootstrap)
    elif args.command == "evaluate-robustness":
        from .evaluate_robustness import evaluate
        result = evaluate(args.run, args.cache, args.seed, args.bootstrap)
    elif args.command == "select-interventions":
        from .intervene import select
        result = select(args.cache, args.output, args.top_k, args.head_sweep)
    elif args.command == "intervene":
        from .intervene import evaluate
        result = evaluate(args.cache, args.selection, args.output, args.random_repeats,
                          not args.no_controls, args.patch, args.bootstrap)
    elif args.command == "make-report":
        from .make_report import make_report
        result = make_report(args.run, args.interventions)
    else:
        result = demo(args.output, args.witnesses, args.threads)
    print(json.dumps(result, indent=2))
