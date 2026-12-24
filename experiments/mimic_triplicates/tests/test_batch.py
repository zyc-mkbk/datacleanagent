import asyncio
import json
import os
from pathlib import Path
import time
import pytest
import plan_budget as q
import budgeting as b
import layout as m
import replay

def row(idx,window=95,week=80):
    return dict(slot=idx,at=100,window=window,week=week,window_end=800,week_end=75000)
def test_reserves_and_time():
    a=row(1,100,4)
    other=row(2,10)
    assert not q.admit([a,other],1,100)['allow']
    assert q.admit([row(1),row(2)],500,100)['allow']
    assert not q.admit([row(1),row(2)],500,200)['allow']
    assert not q.admit([row(1),{'slot':2,'error':'timeout'}],100,101)['allow']
    assert not q.admit([row(1),row(1)],100,101)['allow']
    assert q.rank([a,other],101,0,{})==[]
    assert q.rank([row(1,80),row(2,99)],101,0,{})==[1,0]
    assert q.rank([row(1),row(2)],101,0,{0:120})==[1]
def test_malformed():
    raw=dict(model_name='general',start_time=0,end_time=800000,weekly_start_time=0,weekly_end_time=75000000,
             current_interval_remaining_percent=90,current_weekly_remaining_percent=40)
    resp={'base_resp':{'status_code':0},'model_remains':[raw]}
    assert q.parse(resp,1,100)['week']==40
    with pytest.raises(ValueError): q.parse(resp,1,800)
    for bad in [-1,101,True,None,'90',float('nan')]:
        raw['current_interval_remaining_percent']=bad
        with pytest.raises(ValueError): q.parse(resp,1,100)
def test_hosts():
    assert q.supported('https://api.minimaxi.com/v1','MiniMax-M3',['x','y'])
    for host in ['https://api.minimaxi.com.invalid/v1','http://api.minimaxi.com','https://x@api.minimaxi.com']:
        assert not q.supported(host,'MiniMax-M3',['x','y'])
    assert not q.supported('https://api.minimaxi.com','MiniMax-M3',['x','x'])
def test_no_quota_retry_and_redaction(monkeypatch,capsys):
    state=iter([[row(1,1),row(2,5)],[row(1,5),row(2,99)]])
    monkeypatch.setattr(q,'query',lambda keys:next(state))
    monkeypatch.setattr(q.time,'time',lambda:101.)
    waits=[]
    async def delay(t): waits.append(t)
    monkeypatch.setattr(asyncio,'sleep',delay)
    plan=q.PlanBudget()
    assert asyncio.run(plan.order(('red-one','red-two'),0))==[1]
    assert waits and plan.requests==1 and 'red-' not in capsys.readouterr().err
def test_forecast_excludes_reset(monkeypatch):
    data=[dict(at=100,issued=0,rows=[row(1,70),row(2,70)]),
          dict(at=180,issued=6,rows=[row(1,68),row(2,70)]),
          dict(at=245,issued=12,rows=[row(1,96),row(2,100)])]
    assert b.costs(data)['window']=={'calls':6,'drain':2}
    monkeypatch.setattr(b,'expected',lambda run:1000 if run.rep==3 else 450)
    choice=b.order([m.Run('k29-4p7',3),m.Run('i48-1p6',2)],[row(1,70),row(2,70)],{'window':.17,'week':.024},101)
    assert choice['selected']=='i48-1p6.r2'
def test_new_runs_distinct():
    assert len(m.BATCH)==16 and sum(r.fresh for r in m.BATCH)==15
    assert len(set(r.test for r in m.ALL))==len(set(r.exp for r in m.ALL))==24
    assert m.BATCH[0].key==m.ENTERED
    for bad in ['../../k29-4p7.r2','i48-4p7.r0','k29-1p6.r4']:
        with pytest.raises(RuntimeError):m.Run.parse(bad)
def test_reservation_exactly_once(monkeypatch,tmp_path):
    monkeypatch.setattr(m,'ROOT',tmp_path)
    run=m.Run('n18-1p6',3)
    replay.reserve(run,{'n':42})
    with pytest.raises(RuntimeError):replay.reserve(run,{'n':43})
    assert m.read(run.host/'test_reservation.json')==m.read(run.meta/'launch.json')=={'n':42}
    with pytest.raises(RuntimeError):replay.unreserved(m.Run('i48-4p7',1))
    with pytest.raises(FileExistsError):m.save(run.meta/'launch.json',{'n':43})
def test_winner():
    candidate=dict(round=2,score=.86,best=True,withdrawn=False,replay_failed=False,code_sha256='x',model_sha256='m')
    report=dict(status='SUCCESS_REPRODUCIBLE',selected_code_round=2,standalone_identical=True,standalone_check='PASS',
                best_score=.86,reproducible_score=.86,code_sha256='x',model_sha256='m')
    check=dict(status='PASS',identical=True,selected_code_round=2,code_sha256='x')
    assert replay.selected(report,{'combinations':[candidate]},check)==candidate
    for diff in (dict(status='ERROR'),dict(model_sha256='bad'),dict(reproducible_score=.84),dict(standalone_identical=False)):
        with pytest.raises(RuntimeError):replay.selected({**report,**diff},{'combinations':[candidate]},check)
    with pytest.raises(RuntimeError):replay.selected(report,{'combinations':[candidate,candidate]},check)

def test_actual_rotation(monkeypatch):
    from lib import agent_runtime as rt
    from lib import plan_budget as real
    monkeypatch.setenv('DCA_PLAN_GUARD','1')
    calls=[]
    class Throttled(Exception):
        status_code=429
    async def api(self,*args,**kwargs):
        calls.append(kwargs['extra_headers']['Authorization'])
        if len(calls)==1:raise Throttled()
        return 100
    monkeypatch.setattr(rt.ManagedOpenAIChatModel,'_call_api',api)
    def rows(keys):
        t=int(time.time())
        return [dict(row(i,w),at=t,window_end=t+3600,week_end=t+5000) for i,w in [(1,60),(2,95)]]
    monkeypatch.setattr(real,'query',rows)
    async def run():
        model=rt.RotatingOpenAIChatModel(model='MiniMax-M3',base_url='https://api.minimaxi.com/v1',api_keys=['fake-a','fake-b'])
        try:
            assert await model._call_api()==100
            assert await model._call_api()==100
        finally:
            await model.aclose()
    asyncio.run(run())
    assert calls==['Bearer fake-b','Bearer fake-a','Bearer fake-a']

