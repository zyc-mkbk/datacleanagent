from pathlib import Path
from types import SimpleNamespace
import hashlib
import os
import json
import pytest
import archive as ar
import pack_history as h
import unpack

def tree(tmp_path,monkeypatch):
    root=tmp_path.resolve()
    src=root/'legacy'
    dest=root/'archives'
    monkeypatch.setattr(h,'HISTORY',root/'history')
    monkeypatch.setattr(h,'PACKS',dest)
    monkeypatch.setattr(ar,'GIB',1)
    monkeypatch.setattr(h,'capacity',lambda:dict(disk_gib=100))
    monkeypatch.setattr(h,'reconcile',lambda r:'verified')
    monkeypatch.setattr(h,'extras',lambda r:{'recovered':root/'separate'})
    monkeypatch.setitem(h.EXPECTED,'i48-1p6.r1',2)
    first=src/'val/host/rounds/round_0001/detection/predictions.csv'
    second=src/'val/host/rounds/round_0002/candidate/train/review/combined_predictions.csv'
    small=src/'val/host/rounds/round_0001/evidence/pseudo_cells.csv'
    others=[src/'test/host/test_result_package/icu/chartevents.csv',src/'val/host/rounds/round_0001/code/repair.py',
            src/'val/host/report.json',src/'val/host/reproducible_snapshot/pipeline.py',root/'separate/test/a.csv']
    for p in [first,second,*others,small]:
        p.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
        p.write_bytes(b'1'*((1<<20) if p!=small else 92))
    return SimpleNamespace(exp=src,rep=1,key='i48-1p6.r1',fresh=False),first,second,others+[small]

def test_verified_whole_restore_and_idempotency(tmp_path,monkeypatch):
    r,a,b,others=tree(tmp_path,monkeypatch)
    h.handle(r,True)
    assert a.is_file() and b.is_file() and not h.PACKS.exists()
    h.handle(r,False)
    assert not a.exists() and not b.exists()
    assert all(f.exists() for f in others)
    manifest=h.PACKS/(r.key+'.manifest.json')
    recovered=tmp_path.resolve()/'extracted'
    assert unpack.restore(manifest,recovered)==(r.key,8)
    assert (recovered/'run'/a.relative_to(r.exp)).read_bytes()==b'1'*(1<<20)
    assert (recovered/'recovered/test/a.csv').is_file()
    assert h.read(h.HISTORY/r.key/'receipt.json')['retired_csv_count']==2
    h.handle(r,False)

@pytest.mark.parametrize('bad',['mismatch','write','digest','hardlink','symlink','count','target','partial','existing'])
def test_do_not_unlink_if_unsafe(bad,tmp_path,monkeypatch):
    r,a,b,others=tree(tmp_path,monkeypatch)
    if bad=='count':monkeypatch.setitem(h.EXPECTED,r.key,3)
    if bad=='mismatch':
        real=ar.verify
        def change(p,checks):
            real(p,checks)
            b.write_bytes(b'2'*(1<<20))
        monkeypatch.setattr(ar,'verify',change)
    if bad=='write':
        def reject(*args):raise OSError('disk full')
        monkeypatch.setattr(ar,'write_archive',reject)
    if bad=='digest':
        real=ar.publish
        def corrupt(*args):
            x,y=real(*args)
            with (h.PACKS/x['name']).open('ab') as f:f.write(b'corrupt')
            return x,y
        monkeypatch.setattr(ar,'publish',corrupt)
    if bad=='hardlink':os.link(a,tmp_path/'extra')
    if bad=='symlink':(a.parent/'other.csv').symlink_to(a)
    if bad=='target':(a.parent/'unregistered.csv').write_bytes(a.read_bytes())
    if bad=='partial':h.save(h.HISTORY/r.key/'plan.json',{})
    if bad=='existing':h.save(h.PACKS/(r.key+'.manifest.json'),{})
    with pytest.raises((RuntimeError,OSError)):h.handle(r,False)
    assert all(p.is_file() for p in [a,b,*others])

@pytest.mark.parametrize('suffix',['test/x.csv','val/host/rounds/round_0001/code/chartevents.csv',
    'val/host/rounds/round_0001/reference/icu/chartevents.csv',
    'val/host/rounds/round_0001/validation/raw/hosp/poe.csv',
    'val/host/rounds/round_0001/frozen/predictions.csv',
    'val/host/rounds/round_00x1/train/agent_reviews.csv'])
def test_protected_paths(suffix):assert not h.allowed('run/'+suffix)
