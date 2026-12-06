# How Code Language Models Represent Security Repairs

SCO course project at FIT BUT · Matej Olexa

This project studies what changes inside a code language model when a function is
repaired. It compares layer activations, the model's vulnerability verdicts, and
the behavior of generated Java code. The main experiments use frozen
Qwen2.5-Coder-7B-Instruct and Qwen3.5-9B checkpoints.

[Blog post](https://olexamatej.github.io/blogs/code-model-security-repairs.html) ·
[Course paper (PDF)](text/project.pdf) · [Presentation (PDF)](presentation/sco.pdf) ·
[Figures](finalization/visualizations/README.md)

## Selected results

- On the studied open-source repair pairs, the Qwen2.5-Coder activation score
  ranked the repair higher in **10/10 Java SQL injection pairs** and **10/10 C/C++
  memory repair pairs**. Its binary verdict correctly labeled both versions in
  **0/10** of those C/C++ pairs.
- Patching selected attention heads also shifted answers to an unrelated
  loop-detection question, limiting the evidence for SQL injection specificity.
- Steering gave no reliable gain when generating Java from scratch. In an
  exploratory refactoring pilot on existing vulnerable code, the count of
  functional outputs that passed security checks rose from **91/120 to 100/120**
  across eight development task families.

## Run the CPU demo

Python 3.10+ is required. The demo uses a tiny, randomly initialized Qwen2 model
and synthetic pairs. It exercises activation extraction, linear probes, lexical
baselines, robustness checks, and component interventions without downloading
model weights. Its scores serve as a pipeline check.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
bash scripts/run-local.sh --output runs/demo
python -m pytest -q
```

Open `runs/demo/report/report.md` for the demo tables and plots.

## Repository contents

| Path | Contents |
| --- | --- |
| [sco/](sco/) | Python CLI for paired data preparation, activation extraction, probing, and inference-time interventions |
| [datasets/sco-control-v1/](datasets/sco-control-v1/README.md) | Controlled C benchmark with 64 pairs across 16 template families |
| [finalization/visualizations/](finalization/visualizations/README.md) | Figure gallery and the CSV and JSON inputs used to render it |
| [finalization/analysis/](finalization/analysis/README.md) | CPU reanalysis, aggregate benchmark tables, and cache requirements |
| [text/](text/README.md) | Course paper, bibliography, and LaTeX build instructions |

The gallery can be regenerated from the bundled tables. The large-model results
in the paper use archived datasets, activations, and generation runs.
