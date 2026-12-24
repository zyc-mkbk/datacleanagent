"""Offline prototype for the audited N18 Val script. No editable source accepted."""
from __future__ import annotations
import ast
import hashlib
import inspect
from pathlib import Path

AUDITED_SCRIPT='63618ac47af3427fa799af397dbca2b6933559387a891a689266fe51f4f1149f'


class _ChronologicalWitness:
    """First matching row in already repaired prefix or still original suffix."""
    def __init__(self, rows):
        self.first = {}
        self.future = {}
        self.processed = 0
        for pos in range(len(rows),0,-1):
            row = rows[pos-1]
            if (row.get('endtime') or '').strip() and (row.get('starttime') or '').strip():
                key = (row.get('stay_id') or '').strip()
                self.future.setdefault(key,[]).append(pos)

    def lookup(self,i,stay):
        if i != self.processed+1:
            raise RuntimeError('nonsequential witness request')
        pos = self.first.get(stay)
        if pos is None:
            future = self.future.get(stay)
            while future and future[-1]<=i:
                future.pop()
            if not future:
                return []
            pos = future[-1]
        return [['icu/inputevents',pos,'endtime']]

    def finish(self,i,row):
        if i != self.processed+1:
            raise RuntimeError('unexpected row order')
        self.processed = i
        if (row.get('endtime') or '').strip() and (row.get('starttime') or '').strip():
            key = (row.get('stay_id') or '').strip()
            self.first.setdefault(key,i)


def rewrite(raw):
    if hashlib.sha256(raw).hexdigest()!=AUDITED_SCRIPT:
        raise ValueError('unaudited source')
    tree=ast.parse(raw)
    fn,=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='repair_inputevents']
    loop,=[n for n in fn.body if isinstance(n,ast.For) and n.lineno==966 and n.end_lineno==1153]
    lines=raw.decode('utf8').splitlines(keepends=True)
    call='_shift_witness(rows, i, sid_fixed)'
    if (lines[loop.lineno-1].strip()!='for i, r in enumerate(rows, start=1):'
            or lines[1094].strip()!=call+',' or sum(x.count(call) for x in lines)!=1
            or any(isinstance(n,(ast.Break,ast.Continue,ast.Return)) for n in loop.body)):
        raise ValueError('loop shape changed')
    lines[1094]=lines[1094].replace(call,'_ordered_witness_lookup.lookup(i, sid_fixed)')
    lines.insert(loop.end_lineno,'        _ordered_witness_lookup.finish(i, r)\n')
    lines.insert(loop.lineno-1,'    _ordered_witness_lookup = _ChronologicalWitness(rows)\n')
    lines.insert(fn.lineno-1,inspect.getsource(_ChronologicalWitness)+'\n\n')
    patch=''.join(lines).encode()
    compile(patch,'repair.py','exec')
    return patch


def combine(source: Path, dest: Path, expected: str):
    from workflow.graph_replay import tree_sha256,snapshot_code
    from iso_cache import propose
    if dest.exists() or dest.is_symlink() or source.resolve()!=source or dest.parent.resolve()!=dest.parent:
        raise RuntimeError('need fresh private workspace')
    if snapshot_code(source,dest)!=expected:
        raise RuntimeError('unbound pipeline')
    path=dest/'repair.py'
    patch=propose(rewrite(path.read_bytes()))
    if patch is None:
        raise RuntimeError('unverified time function')
    path.write_bytes(patch)
    if tree_sha256(source)!=expected:
        raise RuntimeError('source changed')
    return tree_sha256(dest)
