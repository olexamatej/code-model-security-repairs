# SCO-Control-v1

Author-created synthetic C11 memory-safety diagnostic dataset, version 1.0.0.
No external dataset or model-generated labels are used.

64 vulnerable/patched pairs, 128 original functions,
512 records with original, rename, format and comment variants.
Two balanced classes within each CWE, split and transformation. Each CWE has eight
template families; each family has 4 correlated instances.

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

Seed: 42. Per CWE: four train, two validation, two test families.
Groups per split: {'train': 8, 'validation': 4, 'test': 4}. Every pair, constant variant and
syntactic transformation of a template stays together. No exact token duplicate
may cross splits. Treat a template group as the bootstrap unit.
Different templates can share the same underlying bug mechanism. This is a
template-held-out diagnostic, not a claim of unseen semantic mechanisms, project
generalization or 64 independent programs.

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
python3 -m sco build-dataset --output datasets/sco-control-v1 --seed 42 --instances 4
python3 -m sco validate-witnesses --input datasets/sco-control-v1/samples.jsonl --output /tmp/sco-validation.json
```

Deterministic JSONL contents; compiler/platform evidence can vary by environment.
Validation: True. Use a fresh model cache after a
dataset or code change. A matching `configs/control-demo.json` is provided for
testing the pipeline without downloading model weights.

## Limits

Synthetic templates, small numbers of independent groups, artificial input
domains, and possible lexical shortcuts limit scientific conclusions. Compare
TF-IDF and length baselines. These data are useful for pipeline regression,
transformation checks and controlled interventions. Real-world evaluation still
requires separately obtained PrimeVul data; this dataset is not PrimeVul.
