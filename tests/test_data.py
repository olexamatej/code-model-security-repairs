from dataclasses import replace

import pytest

from sco.common import audit_samples, load_samples, read_json, write_jsonl
from sco.prepare_data import controlled_samples, import_primevul, write_dataset
from sco.transform_code import UnsupportedTransform, format_code, rename_locals, strip_comments, transform_dataset


def test_transforms_preserve_complete_pairs_and_family_splits(tmp_path):
    originals = controlled_samples(instances=1)
    source, output = tmp_path / "original.jsonl", tmp_path / "transformed.jsonl"
    write_dataset(originals, source)
    transform_dataset(source, output)
    samples = load_samples(output)
    assert len(samples) == len(originals) * 4
    assert read_json(str(output) + ".audit.json")["skipped"] == []
    for s in samples:
        assert s.split == next(o.split for o in originals if o.pair_id == s.pair_id)


def test_renaming_resolves_shadowing_and_leaves_members_and_literals():
    code = '''int process(int index) {
  int result = index;
  { int index = 7; result += index; }
  return result + index + "index"[0];
}'''
    renamed = rename_locals(code)
    assert "int local_0" in renamed
    assert "int local_1 = local_0" in renamed
    assert "int local_2 = 7; local_1 += local_2" in renamed
    assert 'return local_1 + local_0 + "index"[0]' in renamed
    fields = rename_locals("int process(struct Box *box, int member) { return box->member + member; }")
    assert "local_0->member + local_1" in fields


@pytest.mark.parametrize("code", ["#define X a\nint f(int a) { return X; }",
                                  "namespace N { int f(int a) { return a; } }",
                                  "int f(int a) { goto end; end: return a; }"])
def test_unsafe_renames_are_explicitly_rejected(code):
    with pytest.raises(UnsupportedTransform):
        rename_locals(code)


def test_lexical_edits_preserve_raw_strings_directives_and_comments():
    code = '#include <x/y.h>\nconst char *x = R"tag(a  // b)tag"; // comment\nint f() { return 0; }'
    result = format_code(code)
    assert result.startswith("#include <x/y.h>\n")
    assert 'R"tag(a  // b)tag"' in result
    assert "// comment\n" in result
    assert '"http://site/*literal*/"' in strip_comments('char *x="http://site/*literal*/"; /* remove */')
    with pytest.raises(UnsupportedTransform):
        format_code("#define X a \\\n b")


def test_audit_rejects_related_pairs_crossing_splits():
    samples = controlled_samples(instances=2)
    pair_id = samples[0].pair_id
    changed = [replace(s, split="test" if s.split != "test" else "train") if s.pair_id == pair_id else s
               for s in samples]
    with pytest.raises(ValueError, match="Cross-split leakage"):
        audit_samples(changed)


def test_comment_removal_respects_preprocessor_line_splicing():
    code = "int x; // comment \\\n still a comment\nint y;"
    clean = strip_comments(code)
    assert "still a comment" not in clean
    assert "int x;" in clean and "int y;" in clean
    assert clean.count("\n") == code.count("\n")
    split_delimiter = "/\\\n/ remove me\nint x;"
    assert "remove me" not in strip_comments(split_delimiter)
    literal = 'char *s="line\\\ncontinued";'
    assert strip_comments(literal) == literal


def test_audit_rejects_comment_only_duplicates_across_splits():
    samples = controlled_samples(instances=1)
    pair = samples[:2]
    split = "test" if pair[0].split != "test" else "train"
    duplicate = [replace(s, id=s.id + "copy", pair_id=s.pair_id + "copy", group_id="copy", split=split,
                         code="/* different comment */\n" + s.code) for s in pair]
    with pytest.raises(ValueError, match="Cross-split leakage"):
        audit_samples(pair + duplicate)


def prime_pair(index, commit, value, cve=None):
    return [{"idx": index + label, "target": label, "commit_id": commit,
             "func": f"int process(int a) {{ /* class hint */ return a {'+' if label else '-'} {value}; }}",
             "cwe": ["CWE-787"], "cve": cve or []} for label in (0, 1)]


def test_primevul_preserves_official_pairs_and_joins_related_groups(tmp_path):
    path = tmp_path / "train_paired.jsonl"
    write_jsonl(path, prime_pair(0, "commit-a", 1, ["CVE-1"]) + prime_pair(2, "commit-b", 2, ["CVE-1"]))
    output = tmp_path / "prepared.jsonl"
    import_primevul({"train": path}, output, cwes=["CWE-787"])
    samples = load_samples(output)
    assert len(samples) == 4
    assert len({s.group_id for s in samples}) == 1
    assert all("class hint" not in s.code for s in samples)
    assert all(s.context == "" for s in samples)


def test_primevul_audits_before_cwe_filter(tmp_path):
    train, test = tmp_path / "train.jsonl", tmp_path / "test.jsonl"
    write_jsonl(train, prime_pair(0, "same-commit", 1))
    write_jsonl(test, prime_pair(2, "same-commit", 2))
    with pytest.raises(ValueError, match="Cross-split leakage"):
        import_primevul({"train": train, "test": test}, tmp_path / "out.jsonl", cwes=["CWE-416"])


def test_primevul_does_not_guess_nonadjacent_pairs(tmp_path):
    path = tmp_path / "unpaired.jsonl"
    rows = prime_pair(0, "a", 1) + prime_pair(2, "a", 2)
    write_jsonl(path, [rows[0], rows[2], rows[1], rows[3]])
    with pytest.raises(ValueError, match="opposite targets"):
        import_primevul({"train": path}, tmp_path / "out.jsonl")


def test_primevul_filters_explicit_class_names_as_complete_pairs(tmp_path):
    path = tmp_path / "train.jsonl"
    rows = prime_pair(0, "a", 1) + prime_pair(2, "b", 2)
    rows[0]["func"] = rows[0]["func"].replace("process", "example_good")
    write_jsonl(path, rows)
    output = tmp_path / "out.jsonl"
    import_primevul({"train": path}, output)
    assert len(load_samples(output)) == 2
    assert len(read_json(str(output) + ".audit.json")["class_hint_filtered_pairs"]) == 1
