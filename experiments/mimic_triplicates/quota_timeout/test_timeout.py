"""Replay only the nonclinical numeric envelope of the 24 Dec 10:47:55 quota timeout."""
import asyncio
import importlib.util
import itertools
import json
import os
from pathlib import Path
import time
import pytest
import plan_budget as gate

def row(slot,window=90,week=96):
    return dict(slot=slot,at=100,window=window,week=week,window_end=15000,week_end=198000)

def fail(slot,error='TimeoutError'):
    return dict(slot=slot,error=error)

def test_reserve_limits_when_other_slot_is_unknown():
    for win,wk in [(0,78),(10,78),(89,4)]:
        assert gate.rank([fail(1),row(2,win,wk)],100,0,{})==[]
    assert gate.rank([fail(1),row(2)],100,0,{1:150})==[]
    assert gate.rank([row(1),fail(2)],191,0,{})==[]

@pytest.mark.parametrize('rows,answer',[
    ([fail(1),row(2,0,78)],[]),
    ([fail(1),fail(2,'http_503')],[]),
    ([fail(1),row(2)],[1]),
    ([row(1),fail(2,'ValueError')],[0]),
    ([row(2),fail(1)],[1]),
])
def test_one_failed_query_never_authorizes_unknown_slot(rows,answer):
    assert gate.rank(rows,101,0,{})==answer
    assert not gate.admit(rows,1,101)['allow']

def test_exact_trigger_and_real_wait(monkeypatch,capsys):
    feed=iter([[fail(1),row(2,0,78)],[fail(1),fail(2)],[row(1),row(2,0,78)]])
    monkeypatch.setattr(gate,'query',lambda _:next(feed))
    monkeypatch.setattr(gate.time,'time',lambda:100)
    waits=[]
    async def sleep(n):waits.append(n)
    monkeypatch.setattr(asyncio,'sleep',sleep)
    guard=gate.PlanBudget()
    assert asyncio.run(guard.order(('fake-secret-one','fake-secret-two'),1))==[0]
    assert guard.requests==1 and waits==[30,30]
    output=capsys.readouterr().err
    assert 'fake-secret' not in output
    events=[json.loads(x.split(' ',1)[1]) for x in output.splitlines()]
    assert [e['stage'] for e in events]==['sample','hold','sample','hold','sample','choose']
    assert [e['issued'] for e in events]==[0,0,0,0,0,1]

def test_healthy_slot_still_guarded(monkeypatch):
    feed=iter([[fail(1),row(2)],[row(1,46),fail(2)]])
    monkeypatch.setattr(gate,'query',lambda _:next(feed))
    monkeypatch.setattr(gate.time,'time',lambda:100)
    async def flow():
        g=gate.PlanBudget()
        assert await g.order(('mock-1','mock-2'),0)==[1]
        assert g.refresh
        assert await g.order(('mock-1','mock-2'),1)==[0]
        assert g.requests==2
    asyncio.run(flow())

def test_cooldown_and_retry(monkeypatch):
    clock=[100]
    monkeypatch.setattr(gate,'query',lambda _:[row(1),fail(2)])
    monkeypatch.setattr(gate.time,'time',lambda:clock[0])
    waits=[]
    async def sleep(n):
        waits.append(n)
        clock[0]+=n
        assert len(waits)<6
    monkeypatch.setattr(asyncio,'sleep',sleep)
    g=gate.PlanBudget()
    g.rejected(0,type('Rejected',(Exception,),{'status_code':429})())
    assert asyncio.run(g.order(('mock-1','mock-2'),0))==[0]
    assert sum(waits)>=65 and g.requests==1

def test_valid_rank_identical():
    old_path=Path(os.environ['PREVIOUS_GUARD'])
    spec=importlib.util.spec_from_file_location('old_gate',old_path)
    old=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    n=0
    for w1,w2,wk1,wk2,t,last,cd in itertools.product([0,10,11,50,100],[0,10,11,50,100],[0,4,5,95],[0,4,5,95],[100,191],[-1,0,1],[{},{1:103},{0:99},{0:130,1:130}]):
        rows=[row(1,w1,wk1),row(2,w2,wk2)]
        assert old.rank(rows,t,last,cd)==gate.rank(rows,t,last,cd)
        n+=1
    assert n==9600
