"""Only shorten pure scans of local row-number buckets. Never compile Agent text."""
from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path

from workflow.graph_replay import load_graph_submission, snapshot_code, tree_sha256

_LIMIT = "_dca_evidence_prefix"


@dataclass(frozen=True)
class Site:
    file: str
    line: int
    column: int
    end: int
    before_function: int
    count: int
    expression: bytes
    sliced: bool

    def describe(self, index: int) -> dict:
        # Prompt contains no source literals, row values, filenames or host paths.
        return dict(id=index, line=self.line, limit=self.count,
                    usage="ordered_slice" if self.sliced else "truth_and_first",
                    scan="enumerated_row_numbers_excluding_self")


def _integer(node, n):
    return isinstance(node, ast.Constant) and type(node.value) is int and node.value == n


def _enumerated(expr, parents):
    """The compared and stored numbers must originate in a live enumerate loop."""
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Add) and _integer(expr.right, 1):
        expr = expr.left
    if not isinstance(expr, ast.Name):
        return False
    node = expr
    while node in parents:
        node = parents[node]
        if isinstance(node, ast.For) and isinstance(node.target, ast.Tuple) and len(node.target.elts) == 2:
            index = node.target.elts[0]
            if isinstance(index, ast.Name) and index.id == expr.id:
                call = node.iter
                if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
                        and call.func.id == "enumerate" and len(call.args) == 1 and not call.keywords):
                    return False
                return not any(isinstance(v, ast.Name) and v.id == index.id
                               and not isinstance(v.ctx, ast.Load) and v is not index for v in ast.walk(node))
    return False


def _plain_bucket(name, fn, parents, matches):
    """A fresh dict of lists, built only by setdefault(..., []).append(row number)."""
    created = appended = 0
    if any(a.arg == name for a in ast.walk(fn) if isinstance(a, ast.arg)):
        return False
    for ref in ast.walk(fn):
        if not isinstance(ref, ast.Name) or ref.id != name:
            continue
        parent = parents[ref]
        if (isinstance(parent, ast.Assign) and parent.targets == [ref]
                and isinstance(parent.value, ast.Dict) and not parent.value.keys):
            created += 1
            continue
        if not isinstance(parent, ast.Attribute) or parent.value is not ref:
            return False
        call = parents[parent]
        if not isinstance(call, ast.Call) or call.func is not parent or call.keywords or len(call.args) != 2:
            return False
        if call in matches:
            continue
        if parent.attr != "setdefault" or not isinstance(call.args[1], ast.List) or call.args[1].elts:
            return False
        method = parents[call]
        append = parents[method]
        if not (isinstance(method, ast.Attribute) and method.attr == "append"
                and isinstance(append, ast.Call) and append.func is method and len(append.args) == 1
                and not append.keywords and _enumerated(append.args[0], parents)):
            return False
        appended += 1
    return created == 1 and appended > 0


def _first_only(name, fn, parents):
    first = False
    for ref in ast.walk(fn):
        if not isinstance(ref, ast.Name) or ref.id != name or isinstance(ref.ctx, ast.Store):
            continue
        use = parents[ref]
        if isinstance(use, ast.If) and use.test is ref:
            continue
        if (isinstance(use, ast.Subscript) and use.value is ref and isinstance(use.ctx, ast.Load)
                and _integer(use.slice, 0)):
            first = True
            continue
        return False
    return first


def _match(stmt, fn, parents, lines, filename):
    if len(stmt.targets) != 1 or not isinstance(stmt.targets[0], ast.Name):
        return None
    expr = stmt.value
    if expr.lineno != expr.end_lineno:
        return None
    sliced = isinstance(expr, ast.Subscript) and isinstance(expr.slice, ast.Slice)
    if sliced:
        s = expr.slice
        if s.lower or s.step or not any(_integer(s.upper, n) for n in (1, 2)):
            return None
        comp, count = expr.value, s.upper.value
    else:
        comp, count = expr, 1
    if not isinstance(comp, ast.ListComp) or len(comp.generators) != 1:
        return None
    gen = comp.generators[0]
    if gen.is_async or len(gen.ifs) != 1 or not isinstance(gen.target, ast.Name):
        return None
    test, get = gen.ifs[0], gen.iter
    if not (isinstance(test, ast.Compare) and len(test.ops) == 1 and isinstance(test.ops[0], ast.NotEq)
            and isinstance(test.left, ast.Name) and isinstance(comp.elt, ast.Name)
            and comp.elt.id == gen.target.id == test.left.id and _enumerated(test.comparators[0], parents)
            and isinstance(get, ast.Call) and isinstance(get.func, ast.Attribute) and get.func.attr == "get"
            and isinstance(get.func.value, ast.Name) and len(get.args) == 2 and not get.keywords
            and isinstance(get.args[1], (ast.Tuple, ast.List)) and not get.args[1].elts):
        return None
    if not sliced and not _first_only(stmt.targets[0].id, fn, parents):
        return None
    raw = lines[expr.lineno - 1][comp.col_offset:comp.end_col_offset]
    if not raw.startswith(b"[") or not raw.endswith(b"]"):
        return None
    return get, Site(filename, expr.lineno, expr.col_offset, expr.end_col_offset, fn.lineno,
                     count, raw[1:-1], sliced)


def find_sites(code: Path) -> list[Site]:
    sites = []
    for filename in sorted(load_graph_submission(code).code_files):
        if not filename.endswith(".py"):
            continue
        source = (code / filename).read_bytes()
        tree, lines = ast.parse(source), source.splitlines(keepends=True)
        if _LIMIT.encode() in source or (code / "itertools.py").exists():
            continue
        if any((isinstance(n, ast.Name) and n.id == "enumerate" and not isinstance(n.ctx, ast.Load))
               or (isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name == "enumerate")
               or (isinstance(n, ast.arg) and n.arg == "enumerate")
               or (isinstance(n, ast.alias) and (n.asname or n.name) in {"*", "enumerate"})
               for n in ast.walk(tree)):
            continue
        for fn in tree.body:
            if not isinstance(fn, ast.FunctionDef) or fn.decorator_list:
                continue
            parents = {v: node for node in ast.walk(fn) for v in ast.iter_child_nodes(node)}
            if any(isinstance(n, (ast.Nonlocal, ast.Global, ast.ClassDef, ast.AsyncFunctionDef))
                   or (isinstance(n, ast.Name) and n.id in {"locals", "globals", "vars", "eval", "exec"})
                   for n in parents):
                continue
            matches = {}
            for stmt in parents:
                if not isinstance(stmt, ast.Assign):
                    continue
                node = parents[stmt]
                while node is not fn and not isinstance(node, ast.FunctionDef):
                    node = parents[node]
                if node is not fn:
                    continue
                match = _match(stmt, fn, parents, lines, filename)
                if match:
                    get, site = match
                    matches.setdefault(get.func.value.id, {})[get] = site
            for name, group in matches.items():
                if _plain_bucket(name, fn, parents, group):
                    sites.extend(group.values())
    return sorted(sites, key=lambda site: (site.file, site.line, site.column))


def materialize(source: Path, digest: str, dest: Path, ids: list[int]) -> str:
    """Reconstruct from the pinned winner, never a model-provided file or diff."""
    if snapshot_code(source, dest) != digest:
        raise ValueError("unbound optimization source")
    sites = find_sites(dest)
    if (type(ids) is not list or not ids or any(type(i) is not int or not 1 <= i <= len(sites) for i in ids)
            or len(set(ids)) != len(ids)):
        raise ValueError("unknown optimization site")
    changes = {}
    for i in ids:
        site = sites[i - 1]
        changes.setdefault(site.file, []).append(site)
    for filename, edits in changes.items():
        path = dest / filename
        lines = path.read_bytes().splitlines(keepends=True)
        for site in sorted(edits, key=lambda s: (s.line, s.column), reverse=True):
            old = lines[site.line - 1]
            prefix = b"[*" + _LIMIT.encode() + b"((" + site.expression + b"), " + str(site.count).encode() + b")]"
            lines[site.line - 1] = old[:site.column] + prefix + old[site.end:]
        lines.insert(min(s.before_function for s in edits) - 1,
                     f"from itertools import islice as {_LIMIT}\n".encode())
        replacement = b"".join(lines)
        compile(replacement, filename, "exec")
        path.write_bytes(replacement)
    return tree_sha256(dest)
