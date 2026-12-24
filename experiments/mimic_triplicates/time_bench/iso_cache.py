"""Offline experiment only. Never install in a live or already-frozen pipeline."""
from __future__ import annotations

import ast
from pathlib import Path

EXPECTED = """def parse_dt(text: str):
    if not text:
        return None
    t = pd.to_datetime(text, errors='coerce')
    if pd.isna(t):
        return None
    return t.to_pydatetime()
"""

ADDITION = '''
from functools import lru_cache as _dca_lru
from re import compile as _dca_compile
_dca_iso = _dca_compile(r'[0-9]{4}-[0-9]{2}-[0-9]{2}[ T][0-9]{2}:[0-9]{2}:[0-9]{2}(?:[.][0-9]{1,6})?')
_dca_parse_cached = _dca_lru(maxsize=65536)(_dca_parse_exact)


def parse_dt(text: str):
    if type(text) is str and _dca_iso.fullmatch(text):
        return _dca_parse_cached(text)
    return _dca_parse_exact(text)
'''


def propose(raw: bytes):
    """Restrict the trial to one known scalar function and to fixed calendar strings."""
    if b'_dca_' in raw or b'\r' in raw:
        return None
    root=ast.parse(raw)
    matches=[node for node in root.body if isinstance(node,ast.FunctionDef) and node.name=='parse_dt']
    if len(matches)!=1 or ast.dump(matches[0])!=ast.dump(ast.parse(EXPECTED).body[0]):
        return None
    fn=matches[0]
    imported=[node for node in root.body if isinstance(node,ast.Import) for name in node.names
              if name.name=='pandas' and name.asname=='pd']
    if len(imported)!=1:
        return None
    parents={child:node for node in ast.walk(root) for child in ast.iter_child_nodes(node)}
    for n in ast.walk(root):
        if isinstance(n,ast.Name) and n.id=='parse_dt':
            p=parents[n]
            if not isinstance(p,ast.Call) or p.func is not n or not isinstance(n.ctx,ast.Load):
                return None
        if isinstance(n,ast.Name) and n.id in ('pd','type','str') and not isinstance(n.ctx,ast.Load):
            return None
        if isinstance(n,ast.alias) and (n.asname or n.name) in ('*','type','str','parse_dt'):
            return None
        if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef)) and n is not fn and n.name in ('pd','type','str','parse_dt'):
            return None
        if isinstance(n,ast.Attribute) and n.attr in ('to_datetime','isna') and not isinstance(n.ctx,ast.Load):
            return None
    lines=raw.splitlines(keepends=True)
    if not lines[fn.lineno-1].startswith(b'def parse_dt('):
        return None
    lines[fn.lineno-1]=lines[fn.lineno-1].replace(b'def parse_dt(',b'def _dca_parse_exact(',1)
    lines.insert(fn.end_lineno,b'\n'+ADDITION.encode())
    result=b''.join(lines)
    compile(result,'repair.py','exec')
    return result


def materialize(source: Path, dest: Path, expected: str):
    from workflow.graph_replay import tree_sha256,snapshot_code
    if dest.exists() or dest.is_symlink() or source.resolve()!=source or dest.parent.resolve()!=dest.parent:
        raise RuntimeError('need fresh private workspace')
    if snapshot_code(source,dest)!=expected:
        raise RuntimeError('changed source')
    for name in ('re.py','functools.py','re','functools'):
        if (dest/name).exists():
            raise RuntimeError('shadowed import')
    p=dest/'repair.py'
    out=propose(p.read_bytes())
    if out is None:
        raise RuntimeError('no exact eligible function')
    p.write_bytes(out)
    if tree_sha256(source)!=expected:
        raise RuntimeError('unexpected change')
    return tree_sha256(dest)
