"""CPU helpers extracted from the original activation analysis modules."""
import difflib
import re
from collections import defaultdict

import numpy as np

READOUTS = ("neutral_code_mean", "question_code_mean", "question_prompt_end")
ZERO = 1e-12


def relation_groups(keys, metadata):
    parent = {k: k for k in metadata}
    def find(k):
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k
    owners = {}
    for k, r in metadata.items():
        identifiers = ["project:" + str(r.get("project_group") or r.get("project", "")).lower().rstrip("/").removesuffix(".git"),
                       "group:" + str(r.get("group_id", ""))]
        identifiers += ["cve:" + c for c in r.get("cves", [])]
        for related in (r.get("parent_id"), r.get("parent_pair_id")):
            if related in parent:
                parent[find(k)] = find(related)
        for identifier in identifiers:
            if not identifier.split(":", 1)[1]:
                continue
            if identifier in owners:
                parent[find(k)] = find(owners[identifier])
            owners[identifier] = k
    if any(k not in metadata for k in keys):
        raise ValueError("Missing relation metadata for cached pairs")
    return {k: find(k) for k in keys}


def comments_changed(before, after):
    pattern = r'/\*.*?\*/|//[^\r\n]*|"(?:\\.|[^"\\])*"|\x27(?:\\.|[^\x27\\])*\x27'

    def comments(code):
        return [
            match.group()
            for match in re.finditer(pattern, code, re.DOTALL)
            if match.group().startswith(("/*", "//"))
        ]

    return comments(before) != comments(after)


def edit_features(before, after):
    changed = (
        0
        if before == after
        else sum(
            (b - a) + (d - c)
            for tag, a, b, c, d in difflib.SequenceMatcher(None, before, after, autojunk=False).get_opcodes()
            if tag != "equal"
        )
    )

    def api(code):
        masked = re.sub(r'/\*.*?\*/|//[^\n]*|"(?:\\.|[^"\\])*"', " ", code, flags=re.DOTALL)
        return {
            name: len(re.findall(r"\b" + name + r"\b", masked))
            for name in (
                "PreparedStatement",
                "prepareStatement",
                "createStatement",
                "setString",
                "setInt",
                "setObject",
            )
        }

    a, b = api(before), api(after)
    return {
        "changed_characters": changed,
        "character_delta": len(after) - len(before),
        "line_delta": len(after.splitlines()) - len(before.splitlines()),
        "comments_changed": comments_changed(before, after),
        "sql_api_delta": ";".join(k + ":" + str(b[k] - a[k]) for k in a),
        "before_api": a,
        "after_api": b,
    }


def unit(vector):
    vector = np.asarray(vector, dtype=np.float64)
    if not np.isfinite(vector).all():
        raise ValueError("Nonfinite activation direction")
    n = float(np.linalg.norm(vector))
    return None if n <= ZERO else vector / n


def train_direction(pairs, deltas):
    groups = defaultdict(list)
    for pair in pairs:
        if pair["split"] == "train":
            groups[pair["analysis_group"]].append(deltas[pair["id"]])
    if not groups:
        raise ValueError("No fitting groups")
    direction = unit(np.mean([np.mean(groups[key], axis=0) for key in sorted(groups)], axis=0))
    return direction, {key: len(value) for key, value in sorted(groups.items())}
