"""Compile each function once; run every witness in a fresh sanitizer process."""
from __future__ import annotations

import os
import platform
import subprocess
import tempfile
from pathlib import Path

from .common import digest


FLAGS = ["-std=c11", "-O0", "-g", "-fno-pie", "-no-pie", "-fno-omit-frame-pointer",
         "-fsanitize=address,undefined", "-fno-sanitize-recover=all"]


def harness(sample):
    if sample.metadata.get("source") == "controlled":
        meta = sample.metadata
        case = {"name": "trigger", "args": [], "triggers": True,
                "expected_error": "heap-buffer-overflow", "safe_return": 0}
        main = (f"unsigned long n = {int(meta['witness_n'])};\n"
                "int *a = calloc(n, sizeof(int)); if (!a) return 2;\n"
                f"process(a, n, {int(meta['witness_i'])}, {int(meta['witness_v'])});\n"
                "volatile int observed = a[0]; (void)observed; free(a); puts(\"0\"); return 0;")
        return "#include <stdlib.h>\n#include <stdio.h>\n" + sample.code + "\nint main(void) {\n" + main + "\n}", [case]
    if sample.metadata.get("source") != "sco-control-v1":
        raise ValueError("Witnesses require a supported controlled dataset")
    cases = sample.metadata.get("cases", [])
    if not cases or not any(c.get("triggers") for c in cases):
        raise ValueError(f"Missing vulnerability witness: {sample.id}")
    calls = []
    for i, case in enumerate(cases):
        args = case.get("args", [])
        if len(args) != 3 or any(type(a) is not int for a in args):
            raise ValueError(f"Invalid witness arguments: {sample.id}")
        if not (0 <= args[0] <= 32 and -1 <= args[1] <= 64 and 1 <= args[2] <= 100):
            raise ValueError(f"Witness outside the declared input domain: {sample.id}")
        calls.append(f"case {i}: result = process({args[0]}UL, {args[1]}L, {args[2]}); break;")
    source = ("#include <stdlib.h>\n#include <stdio.h>\n#include <stddef.h>\n"
              '_Static_assert(sizeof(int) == 4 && sizeof(long) == 8 && sizeof(void *) == 8, "LP64 required");\n'
              '_Static_assert(sizeof(size_t) == sizeof(unsigned long), "size_t ABI mismatch");\n'
              + sample.code + "\nint main(int argc, char **argv) {\n"
              "int choice = argc > 1 ? atoi(argv[1]) : 0;\nint result;\nswitch (choice) {\n"
              + "\n".join(calls) + '\ndefault: return 99;\n}\nprintf("%d\\n", result);\nreturn 0;\n}\n')
    return source, cases


def validate(samples, compiler="gcc"):
    samples = list(samples)
    if not samples:
        raise ValueError("No samples to validate")
    version = subprocess.run([compiler, "--version"], capture_output=True, text=True, check=True).stdout.splitlines()[0]
    environment = {"compiler": version, "flags": FLAGS, "platform": platform.platform(),
                   "machine": platform.machine(), "asan_options": "detect_leaks=1:halt_on_error=1",
                   "ubsan_options": "halt_on_error=1:print_stacktrace=1"}
    env = {**os.environ, "ASAN_OPTIONS": environment["asan_options"], "UBSAN_OPTIONS": environment["ubsan_options"]}
    results = []
    with tempfile.TemporaryDirectory(prefix="sco-witness-") as directory:
        root = Path(directory)
        for index, sample in enumerate(samples):
            code, cases = harness(sample)
            source, executable = root / "case.c", root / "case"
            source.write_text(code)
            compiled = subprocess.run([compiler, *FLAGS, str(source), "-o", str(executable)],
                                      capture_output=True, text=True, timeout=30)
            outcomes = []
            if not compiled.returncode:
                for case_index, case in enumerate(cases):
                    run = subprocess.run([str(executable), str(case_index)], capture_output=True,
                                         text=True, timeout=10, env=env)
                    expected_error = case.get("expected_error") if sample.label and case["triggers"] else None
                    expected_return = None if expected_error else case.get("safe_return", case.get("return"))
                    if expected_error:
                        passed = (run.returncode != 0 and f"ERROR: AddressSanitizer: {expected_error}" in run.stderr
                                  and "runtime error:" not in run.stderr)
                        if expected_error == "heap-buffer-overflow":
                            passed = passed and "WRITE of size" in run.stderr
                    else:
                        passed = (run.returncode == 0 and run.stdout.strip() == str(expected_return)
                                  and not run.stderr.strip())
                    outcomes.append({"name": case["name"], "args": case["args"], "passed": passed,
                                     "expected_error": expected_error, "expected_return": expected_return,
                                     "exit_code": run.returncode,
                                     "observed_error": expected_error if expected_error and passed else None,
                                     "stdout": run.stdout.strip(), "error": run.stderr[:4000] if not passed else None})
            results.append({"id": sample.id, "code_hash": digest(sample.code),
                            "passed": compiled.returncode == 0 and all(c["passed"] for c in outcomes),
                            "compile_error": compiled.stderr if compiled.returncode else None, "cases": outcomes})
            if index % 64 == 0:
                print(f"Witness validation: {index + 1}/{len(samples)}", flush=True)
    return {"checked": len(results), "case_runs": sum(len(r["cases"]) for r in results),
            "passed": all(r["passed"] for r in results), "environment": environment,
            "dataset_hash": digest([s.to_dict() for s in samples]), "results": results}
