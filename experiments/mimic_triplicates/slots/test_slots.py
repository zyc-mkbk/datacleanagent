import asyncio
from datetime import datetime,timezone
from types import SimpleNamespace
import os
import json

import pytest
import layout as l
import budgeting as b
import round_slots as r
from window_plan import demand, fit, profiles

def accounts(left=30,w=(90,5),week=(65,50)):
    return [dict(slot=i+1,at=100,window_end=100+60*left,week_end=100000,
                window=w[i],week=week[i]) for i in (0,1)]

def late(q):
    return r.plan(q,440,100,.3,.02,[list(range(0,4400,10))],lambda:None)

def test_late_one_key():
    x=late(accounts())
    assert x and x['allow'] and x['method']=='late_handoff' and x['minimum_turn_gap']==0
    assert x['max_current']<=x['current_capacity'][0] and x['max_later']<=300
    assert x['current_capacity'][1]==x['next_full_estimate'][1]==x['weekly_capacity'][1]==0
    assert x['current_capacity'][0]==240

@pytest.mark.parametrize('kind',['too_late','too_early','current','future','wrong_slot','expired','miss',
                                'unobserved','week','both_low','bad_percent','asynchronous'])
def test_reject(kind):
    a=accounts()
    if kind=='too_late':a=accounts(5)
    if kind=='too_early':a=accounts(46)
    if kind=='current':a=accounts(w=(50,5))
    if kind=='future':a=accounts(left=10)
    if kind=='wrong_slot':a[1]['slot']=1
    if kind=='expired':a[1]['week_end']=100
    if kind=='miss':a[1]=dict(slot=2,error='timeout')
    if kind=='unobserved':a[1]['at']=-1
    if kind=='week':a[0]['week']=8.5
    if kind=='both_low':a[0]['window']=10
    if kind=='bad_percent':a[1]['window']=120
    if kind=='asynchronous':a[1]['window_end']+=61
    assert late(a) is None


def test_unreachable_overload():
    times=list(range(0,12800,16))
    cuts=list(range(100,800,100))
    q=accounts(165,(100,100))
    x=r.plan(q,1150,100,.30,.02,[times],lambda:[cuts])
    assert x and x['method']=='round_spacing' and x['minimum_turn_gap']==900
    assert x['unpaced_peak']>600 and x['max_current']<=600 and x['max_later']<=600
    for p in r.spaced(times,cuts,900):
        assert fit(demand(p,1150,165*60),x['current_capacity'],x['next_full_estimate'],x['weekly_capacity'],1150)
    assert not r.plan(q,1000,100,.30,.02,[times],lambda:[cuts])
    assert not r.plan(q,1150,100,.30,.02,[times],lambda:[])
    assert not r.plan(accounts(165,(100,10)),1150,100,.30,.02,[times],lambda:[cuts])
    assert not r.plan(q,1150,100,.30,.02,[times,[0]*800],lambda:[cuts,[1,2]])
    assert not r.plan(accounts(165,(100,100),(12,12)),1150,100,.30,.02,[times],lambda:[cuts])


def test_boundary_ambiguity():
    t=[1,3,7,8,12,14]
    assert r.boundaries(t,[5,11],[2,2],0)==[2,4]
    for ends,counts in [([],[]),([5],[5]),([2,2],[1,1]),([12,20],[5,1]),([4,5],[2]),([0],[0])]:
        with pytest.raises(ValueError):r.boundaries(t,ends,counts,0)

def test_spacing_keeps_intra_turn():
    t=[0,23,34,43,4443,4445]
    ps=list(r.spaced(t,[2,4],900))
    assert ps[0]==[0,23,923,932,1832,1834]
    assert ps[-1]==[0,23,923,932,5332,5334]
    for markers in ([0],[6],[2,2],[4,2],[]):
        with pytest.raises(ValueError):list(r.spaced(t,markers,900))


def test_numeric_timing(tmp_path,monkeypatch):
    monkeypatch.setattr(l,'ROOT',tmp_path)
    run=l.Run('k29-4p7',2)
    l.save(run.meta/'val.quota.json',[dict(issued=0,at=100),dict(issued=11,at=120),dict(issued=20,at=600)])
    l.save(run.meta/'val.usage.json',dict(turns=2))
    p=run.host/'rounds/round_0001/round.json'
    l.save(p,dict(agent=dict(model_calls=12)))
    os.utime(p,(500,500))
    r.record(run,None)
    assert r.historical_cuts(run,r.timing(run))==[11]
    with pytest.raises(ValueError):r.historical_cuts(run,[0]*19)


def test_raw_utc_boundaries(tmp_path):
    run=SimpleNamespace(exp=tmp_path,host=tmp_path/'host',rep=1,meta=tmp_path/'meta')
    log=run.exp/'val/agent_workdir/.agent_runs/only'
    l.save(log/'run_report.json',dict(turns=[dict(tool_calls=6),dict(tool_calls=6)]))
    a=log/'tool_audit.jsonl'
    a.write_text(''.join(json.dumps(dict(started_at=f'2026-12-25T00:00:{i:02d}'))+'\n' for i in range(12)))
    p=run.host/'rounds/round_0001/round.json'
    l.save(p,{})
    n=datetime(2026,12,25,tzinfo=timezone.utc).timestamp()+5.1
    os.utime(p,(n,n))
    assert r.historical_cuts(run,r.timing(run))==[6]
    with pytest.raises(ValueError):r.historical_cuts(run,[0]*12)


def test_worker_unchanged():
    timeline=[0]
    marks=[]
    class Worker:
        async def start(self):marks.append('start')
        async def close(self):marks.append('close')
        async def run_turn(self,text):
            marks.append((text,timeline[0]))
            timeline[0]+=15
            return text
    async def sleep(t):
        timeline[0]+=t
    async def exercise():
        w=r.TurnGate(Worker(),900,lambda:timeline[0],sleep)
        await w.start()
        for i,delay in enumerate([0,800,1000]):
            timeline[0]+=delay
            assert await w.run_turn(str(i))==str(i)
        await w.close()
        assert [v['waited_seconds'] for v in w.waits]==[100,0]
    asyncio.run(exercise())
    assert marks==['start',('0',0),('1',915),('2',1930),'close']


def test_worker_cancellation():
    async def cancel(t):
        raise asyncio.CancelledError
    calls=[]
    async def send(t):
        calls.append(t)
        return 42
    class Base:
        def __init__(self,cfg):self.cfg=cfg
        def _create_worker(self):return SimpleNamespace(run_turn=send)
    assert type(r.make_runner(Base,None,{'method':'late_handoff'})) is Base
    with pytest.raises(ValueError):r.make_runner(Base,None,{'method':'late_handoff','minimum_turn_gap':900})
    obj=r.make_runner(Base,'cfg',{'method':'round_spacing','minimum_turn_gap':900})
    w=obj._create_worker()
    w.sleep=cancel
    assert asyncio.run(w.run_turn('once'))==42
    with pytest.raises(asyncio.CancelledError):asyncio.run(w.run_turn('not sent'))
    assert calls==['once']


def test_priorities(monkeypatch):
    def choose(v):
        return dict(allow=True,method=v[0],minimum_turn_gap=v[1])
    group=[SimpleNamespace(key=k) for k in ('paced','late','normal')]
    settings={'paced':('round_spacing',1200),'late':('late_handoff',0),'normal':('historical_reset_envelope',0)}
    monkeypatch.setattr(b,'forecast',lambda run,*args:choose(settings[run.key]))
    assert b.order(group,None,None)['selected']=='normal'
    assert b.order(group[:2],None,None)['selected']=='late'
    assert b.order(group[:1],None,None)['selected']=='paced'


def test_dispatch_failure(monkeypatch):
    monkeypatch.setattr(b,'expected',lambda r:440)
    def missing(*a):raise FileNotFoundError()
    monkeypatch.setattr(r,'timing',missing)
    rate={'window':.3,'week':.02}
    run=l.Run('n18-1p6',2)
    assert not b.forecast(run,accounts(),rate,100)['allow']
    monkeypatch.setattr(r,'timing',lambda r:list(range(0,4400,10)))
    assert b.forecast(run,accounts(),rate,100)['method']=='late_handoff'
    ample=accounts(60,(99,99))
    assert b.forecast(run,ample,rate,100)==b.direct(run,ample,rate,100)


def test_untrusted_forecast_inputs(monkeypatch):
    monkeypatch.setattr(b,'expected',lambda r:440)
    monkeypatch.setattr(r,'timing',lambda r:list(range(0,4400,10)))
    rate={'window':.3,'week':.02}
    run=l.Run('n18-1p6',2)
    assert not b.forecast(run,[dict(slot=1,error='timeout'),accounts()[1]],rate,100)['allow']
    assert not b.forecast(run,[accounts()[1]],rate,100)['allow']
