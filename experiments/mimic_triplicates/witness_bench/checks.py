"""All inputs to this suite are synthetic. No external files and no model calls."""
from index import _ChronologicalWitness, rewrite
from random import Random
from time import perf_counter
import json
import pytest


def scan(rows,i,stay):
    for pos,row in enumerate(rows,1):
        if pos==i:
            continue
        if (row.get('stay_id') or '').strip()!=stay:
            continue
        if not (row.get('endtime') or '').strip() or not (row.get('starttime') or '').strip():
            continue
        return [['icu/inputevents',pos,'endtime']]
    return []


def row(stay,start='s',end='e'):
    return dict(stay_id=stay,starttime=start,endtime=end)


def test_first_then_future():
    items=[row('z'),row('x'),row('z'),row('y'),row('y')]
    idx=_ChronologicalWitness(items)
    assert idx.lookup(1,'z')==[['icu/inputevents',3,'endtime']]
    items[0]['stay_id']=' x '
    idx.finish(1,items[0])
    assert idx.lookup(2,'x')==[['icu/inputevents',1,'endtime']]
    items[1]['endtime']=''
    idx.finish(2,items[1])
    assert idx.lookup(3,'z')==[]
    assert idx.lookup(3,'y')==[['icu/inputevents',4,'endtime']]
    idx.finish(3,items[2])
    assert idx.lookup(4,'y')==[['icu/inputevents',5,'endtime']]
    with pytest.raises(RuntimeError):
        idx.lookup(3,'z')


@pytest.mark.parametrize('seed',range(10))
def test_repaired_prefix_and_original_suffix(seed):
    random=Random(seed)
    def sample():
        return random.choice([None,'','a',' a ','b',' b','c',' ','z'])
    for _ in range(25):
        items=[row(sample(),sample(),sample()) for _ in range(60)]
        idx=_ChronologicalWitness(items)
        for i,r in enumerate(items,1):
            if random.random()<.6:
                r['stay_id']=sample()
            if random.random()<.6:
                r['endtime']=sample()
            if random.random()<.8:
                for stay in ('','a','b','c','z','missing'):
                    assert idx.lookup(i,stay)==scan(items,i,stay)
            idx.finish(i,r)


def test_unknown_source_rejected():
    with pytest.raises(ValueError):
        rewrite(b'def repair_inputevents(rows): pass')


def synthetic(n):
    # Deliberate worst case: no other valid member of the same group.
    rows=[row(str(i)) for i in range(n)]
    t=perf_counter()
    a=[scan(rows,i,r['stay_id']) for i,r in enumerate(rows,1)]
    original=perf_counter()-t
    t=perf_counter()
    idx=_ChronologicalWitness(rows)
    b=[]
    for i,r in enumerate(rows,1):
        b.append(idx.lookup(i,r['stay_id']))
        idx.finish(i,r)
    indexed=perf_counter()-t
    assert a==b
    return dict(rows=n,scan_seconds=round(original,6),indexed_seconds=round(indexed,6),same=a==b)


if __name__=='__main__':
    print(json.dumps([synthetic(n) for n in (1000,2000,4000,8000)],indent=2))
