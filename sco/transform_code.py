"""Conservative C/C++ lexical edits and binding-aware renaming for parseable C.

Unsupported renames are skipped as complete pairs, never approximated by regex.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, replace

from pycparser import c_ast, c_parser

from .common import audit_samples, load_samples, write_jsonl, atomic_json


class UnsupportedTransform(ValueError):
    pass


@dataclass(frozen=True)
class Token:
    kind: str
    text: str
    start: int


LEX = re.compile(
    r'(?P<space>\s+)|(?P<comment>//[^\n]*|/\*[\s\S]*?\*/)|'
    r'(?P<string>(?:u8|u|U|L)?"(?:\\[\s\S]|[^"\\])*"|(?:u|U|L)?\'(?:\\[\s\S]|[^\'\\])*\')|'
    r'(?P<identifier>[A-Za-z_$][A-Za-z_0-9$]*)|'
    r'(?P<number>\d(?:[\w.]|[eEpP][+-])*)|'
    r'(?P<punct>>>=|<<=|>>=|->\*|\.\*|::|->|\+\+|--|&&|\|\||<=|>=|==|!=|'
    r'\+=|-=|\*=|/=|%=|&=|\|=|\^=|<<|>>|##|\.\.\.|[^\s])'
)
RAW = re.compile(r'(?:u8|u|U|L)?R"([^ ()\\\t\r\n]{0,16})\(')
SPLICE = re.compile(r"\\\r?\n")


def tokenize(code):
    """Keep literals, comments and raw C++ strings indivisible."""
    result, position = [], 0
    while position < len(code):
        raw = RAW.match(code, position)
        if raw:
            end = code.find(")" + raw.group(1) + '"', raw.end())
            if end < 0:
                raise UnsupportedTransform("Unterminated raw string")
            end += len(raw.group(1)) + 2
            result.append(Token("string", code[position:end], position))
            position = end
            continue
        match = LEX.match(code, position)
        if match is None:
            raise UnsupportedTransform(f"Cannot tokenize at {position}")
        result.append(Token(match.lastgroup, match.group(), position))
        position = match.end()
    return result


def strip_comments(code):
    # C removes escaped newlines before recognizing comments. Map the logical
    # source back to physical positions, preserving line numbers and literals.
    logical, offsets = [], []
    position = 0
    while position < len(code):
        splice = SPLICE.match(code, position)
        if splice:
            position = splice.end()
        else:
            logical.append(code[position])
            offsets.append(position)
            position += 1
    result = list(code)
    for token in tokenize("".join(logical)):
        if token.kind == "comment":
            for index in range(offsets[token.start], offsets[token.start + len(token.text) - 1] + 1):
                if result[index] not in "\r\n":
                    result[index] = " "
    return "".join(result)


def lexical_guard(code):
    if re.search(r"\\\r?\n", code):
        raise UnsupportedTransform("Line splicing requires preprocessing")
    if re.search(r"\b__(?:LINE|FILE)__\b|^\s*#\s*line\b", code, re.M):
        raise UnsupportedTransform("Location-sensitive source")


def format_code(code):
    lexical_guard(code)
    # Only widen existing horizontal whitespace. No tokens are joined or split;
    # directive lines (including header names) remain byte-for-byte unchanged.
    directives = set()
    for match in re.finditer(r"^[ \t]*#.*$", code, re.M):
        directives.update(range(match.start(), match.end()))
    return "".join("  " if t.kind == "space" and "\n" not in t.text
                   and not any(p in directives for p in range(t.start, t.start + len(t.text)))
                   else t.text for t in tokenize(code))


def rename_locals(code):
    lexical_guard(code)
    if re.search(r"^[ \t]*#", code, re.M):
        raise UnsupportedTransform("Renaming skips preprocessor input; no macro binding guesses")
    cleaned = strip_comments(code)
    try:
        tree = c_parser.CParser().parse(cleaned)
    except Exception as exc:
        raise UnsupportedTransform(f"Not supported by the C parser: {exc}") from exc
    # Inline assembly, compiler extensions and C++ are rejected by the parser.
    tokens = tokenize(code)
    occupied = {t.text for t in tokens if t.kind == "identifier"}
    line_starts = [0] + [m.end() for m in re.finditer("\n", code)]
    changes, scopes = {}, []
    counter = 0

    def edit(node, old, new):
        if node.coord is None:
            raise UnsupportedTransform("Identifier without a source position")
        offset = line_starts[node.coord.line - 1] + node.coord.column - 1
        token = next((t for t in tokens if t.start == offset), None)
        if token is None or token.text != old:
            raise UnsupportedTransform(f"Cannot map declaration {old} to source")
        changes[offset] = new

    def declare(node):
        nonlocal counter
        if isinstance(node.type, c_ast.FuncDecl):
            raise UnsupportedTransform("Local function declarations require extern binding analysis")
        if not node.name:
            return
        if "extern" in node.storage or "typedef" in node.storage:
            raise UnsupportedTransform("Local extern/typedef declaration")
        if any((isinstance(x, (c_ast.Struct, c_ast.Union)) and x.decls is not None)
               or (isinstance(x, c_ast.Enum) and x.values is not None) for x in walk(node.type)):
            raise UnsupportedTransform("Local aggregate declarations require richer binding analysis")
        while True:
            new = f"local_{counter}"
            counter += 1
            if new not in occupied:
                break
        occupied.add(new)
        scopes[-1][node.name] = new
        declarator = node.type
        while hasattr(declarator, "type") and not isinstance(declarator, c_ast.TypeDecl):
            declarator = declarator.type
        # pycparser locates a pointer Decl at '*'; TypeDecl locates its name.
        edit(declarator, node.name, new)
        visit(node.type)
        visit(node.init)

    def visit(node):
        if node is None:
            return
        if isinstance(node, c_ast.ID):
            for scope in reversed(scopes):
                if node.name in scope:
                    edit(node, node.name, scope[node.name])
                    break
        elif isinstance(node, c_ast.Compound):
            scopes.append({})
            for item in node.block_items or []:
                visit(item)
            scopes.pop()
        elif isinstance(node, c_ast.For):
            scopes.append({})
            for _, child in node.children():
                visit(child)
            scopes.pop()
        elif isinstance(node, c_ast.Decl):
            declare(node)
        elif isinstance(node, c_ast.StructRef):
            visit(node.name)  # member names have their own namespace
        elif isinstance(node, (c_ast.Struct, c_ast.Union)) and node.decls is None:
            return
        elif isinstance(node, c_ast.Enum) and node.values is None:
            return
        elif isinstance(node, (c_ast.Struct, c_ast.Union, c_ast.Enum, c_ast.Typedef)):
            raise UnsupportedTransform("Aggregate/typedef binding is unsupported")
        elif isinstance(node, (c_ast.Label, c_ast.Goto)):
            raise UnsupportedTransform("Label namespace is unsupported")
        else:
            for _, child in node.children():
                visit(child)

    for item in tree.ext:
        if not isinstance(item, c_ast.FuncDef):
            continue
        scopes.append({})
        args = item.decl.type.args
        if args:
            for parameter in args.params:
                if isinstance(parameter, c_ast.Decl):
                    declare(parameter)
        visit(item.body)
        scopes.pop()
    if not changes:
        raise UnsupportedTransform("No supported local declarations")
    return "".join(changes.get(t.start, t.text) for t in tokens)


def walk(node):
    yield node
    for _, child in node.children():
        yield from walk(child)


def add_comment(code):
    lexical_guard(code)
    return "/* Implementation details follow. */\n" + code


TRANSFORMS = {"rename": rename_locals, "format": format_code, "comments": add_comment}


def transform_dataset(source, output):
    samples = load_samples(source)
    originals = [s for s in samples if s.transform == "original"]
    pairs = {}
    for s in originals:
        pairs.setdefault(s.pair_id, []).append(s)
    result, skipped = list(originals), []
    for pair_id, members in sorted(pairs.items()):
        for name, transform in TRANSFORMS.items():
            try:
                changed = [transform(s.code) for s in members]
                if any(a == s.code for a, s in zip(changed, members)):
                    raise UnsupportedTransform("Transformation is a no-op")
                result.extend(replace(s, id=f"{s.base_id}:{name}", code=code, transform=name)
                              for s, code in zip(members, changed))
            except UnsupportedTransform as exc:
                skipped.append({"pair_id": pair_id, "transform": name, "reason": str(exc)})
    audit = audit_samples(result)
    write_jsonl(output, [s.to_dict() for s in result])
    atomic_json(str(output) + ".audit.json", {**audit, "skipped": skipped})
    return audit
