from itertools import product
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import layout as m
import window_plan as w
import budgeting as b


def rows(left=9000, windows=(100,100), weeks=(90,90)):
    return [dict(slot=i+1, at=100, window_end=100+left, week_end=100000,
                 window=windows[i],week=weeks[i]) for i in range(2)]


def steady():
    return [i*20 for i in range(900)]


def test_admission_across_reset():
    report=w.span(rows(),1080,100,.24,.02,[steady()])
    assert report['allow'] and report['cases']==4
    assert 500<=report['max_current']<=580 and 500<=report['max_later']<=580
    assert not w.span(rows(windows=(50,60)),1080,100,.24,.02,[steady()])['allow']
    assert not w.span(rows(17500),1080,100,.24,.02,[steady()])['allow']
    assert not w.span(rows(600),1080,100,.24,.02,[steady()])['allow']
    assert not w.span(rows(weeks=(7,10)),1080,100,.24,.02,[steady()])['allow']
    assert not w.span(rows(),1080,100,.24,.02,[steady(),[i for i in range(900)]])['allow']
    assert not w.span(rows(),1080,100,.24,.02,[[0]*900])['allow']


@pytest.mark.parametrize('kind',['week','diff','stale','end','slot','http','ordinary','empty','short'])
def test_closed(kind):
    current=rows()
    traces=[steady()]
    total=1080
    if kind=='week':current[1]['week']=4
    if kind=='diff':current[0]['window_end']+=61
    if kind=='stale':current[0]['at']=0
    if kind=='end':current[0]['week_end']=99
    if kind=='slot':current[0]['slot']=2
    if kind=='http':current[1]=dict(slot=2,error='http_429')
    if kind=='ordinary':total=750
    if kind=='empty':traces=[]
    if kind=='short':current=rows(200)
    assert w.span(current,total,100,.24,.02,traces) is None


def test_weekly_slot_exhaustion():
    assert not w.fit([480,700],[40,440],[360,360],[2000,650],1180)
    assert not w.fit([700,700],[350,350],[350,350],[600,800],1400)
    assert w.fit([700,700],[350,350],[350,350],[700,700],1400)


def test_capacity_math():
    # Independent brute-force two-window check.
    for n,k,a,b,c,d,x,y in product(range(3),repeat=8):
        feasible=any(i<=a and n-i<=b and j<=c and k-j<=d
                     and i+j<=x and n-i+k-j<=y for i in range(n+1) for j in range(k+1))
        assert feasible==w.fit([n,k],[a,b],[c,d],[x,y],n+k)


def test_only_forecast_oversized(monkeypatch):
    run=m.Run('k29-4p7',2)
    monkeypatch.setattr(b,'expected',lambda case:1080)
    monkeypatch.setattr(b,'timing',lambda case:steady())
    low={'window':.15,'week':.02}
    high={'window':.24,'week':.02}
    assert b.forecast(run,rows(),high,100)['method']=='historical_reset_envelope'
    assert b.forecast(run,rows(),high,100)['allow']
    assert 'method' not in b.forecast(run,rows(),low,100)
    assert not b.forecast(run,rows(windows=(69,88)),low,100)['allow']
    def missing(case):
        raise FileNotFoundError
    monkeypatch.setattr(b,'timing',missing)
    assert not b.forecast(run,rows(),high,100)['allow']


def test_data_sources(tmp_path):
    run=SimpleNamespace(exp=tmp_path,meta=tmp_path)
    audit=run.exp/'val/agent_workdir/.agent_runs/x/tool_audit.jsonl'
    audit.parent.mkdir(parents=True)
    audit.write_text(''.join(json.dumps({'started_at':f'2026-12-23T03:12:{i:02d}+08:00','arguments':'never-export'})+'\n' for i in range(10))+'{}\n')
    assert w.timing(run)==list(range(10))
    meter=run.meta/'val.quota.json'
    meter.write_text(json.dumps([dict(at=300,issued=0),dict(at=320,issued=5),dict(at=350,issued=10)]))
    assert w.timing(run)==[0]*5+[30]*5
    meter.write_text(json.dumps([dict(at=300,issued=5),dict(at=320,issued=3)]))
    with pytest.raises(ValueError):
        w.timing(run)


def test_previous_session(monkeypatch,tmp_path):
    monkeypatch.setattr(m,'ROOT',tmp_path)
    run=m.Run('n18-4p7',3)
    monkeypatch.setattr(b,'usage',lambda case:{'model_calls':398})
    m.save(m.Run('n18-4p7',2).meta/'result.json',dict(model_calls=446))
    assert b.expected(run)==546
    assert b.expected(m.Run('n18-4p7',2))==487


def test_ordering_and_recent_costs(tmp_path,monkeypatch):
    monkeypatch.setattr(m,'ROOT',tmp_path)
    active=[r for r in b.ALL if r.fresh][:6]
    for i,r in enumerate(reversed(active)):
        p=r.meta/'val.cost.json'
        m.save(p,dict(window={'calls':300,'drain':600 if i==0 else 60},week={'calls':300,'drain':3}))
        os.utime(p,(i+1,i+1))
    assert b.learned()['window']==round(1.15*(300+22.5)/1650,5)
