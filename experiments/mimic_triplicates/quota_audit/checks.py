"""Synthetic numeric-only tests. No network requests, model access or data reads."""
import sys
from pathlib import Path
import pytest
from snapshot import as_text, peak_envelope, recent_cost, sparse, weekly_capacity
base=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(base/'admission'),str(base/'ops')]
from window_plan import demand,profiles


def sample(at=0, issued=0, drops=(0,0), end=18000):
    return dict(at=at,issued=issued,rows=[dict(slot=i+1,window=75-drops[i],window_end=end) for i in range(2)])


def test_rates():
    assert recent_cost([])==dict(window=.15,week=.02)
    record=dict(window=dict(calls=391,drain=96),week=dict(calls=392,drain=5))
    assert recent_cost([record])==dict(window=.25189,week=.01697)
    second=dict(window=dict(calls=374,drain=113),week=dict(calls=375,drain=8))
    assert recent_cost([record,second])==dict(window=.29096,week=.02007)
    assert recent_cost([record]+[second]*5)==recent_cost([second]*5)
    second['week']['drain']=-1
    with pytest.raises(ValueError):recent_cost([second])


def test_time_gap():
    r=sample(2000,1,(0,15))
    r['rows'].reverse()
    assert sparse([sample(),r])==[dict(start=0,end=2000,calls=1,drops=[0,15])]


@pytest.mark.parametrize('args',[(600,2,(3,5)), (2000,5,(3,5)),(2000,-1,(0,5)),(2000,1,(1,1),36000),
                                (2000,1,(-1,3)), (2000,1,(0,0))])
def test_reject_ineligible(args):
    assert sparse([sample(),sample(*args)])==[]


def test_independent_weeks():
    assert weekly_capacity([dict(slot=2,week=7),dict(slot=1,week=3)],.02,4)==[0,150]
    assert weekly_capacity([dict(slot=1,week=65),dict(slot=2,week=51)],.02007,4)==[3039,2341]
    for rows in ([],[dict(slot=1,week=4)]*2,[dict(slot=1,week=-1),dict(slot=2,week=6)]):
        with pytest.raises(ValueError):weekly_capacity(rows,.01,4)


def test_peak():
    assert peak_envelope([[0]*400],500,profiles,demand)['min_peak']==500
    t=list(range(0,18000,30))
    split=peak_envelope([t],1000,profiles,demand)
    assert 500 < split['min_peak'] < 530
    together=peak_envelope([t,[0]*400],1000,profiles,demand)
    assert together['min_peak']==1000
    with pytest.raises(ValueError):peak_envelope([],500,profiles,demand)


def test_report():
    data=dict(at='2026-12-23T10:53:00+08:00',active=[],pending=[],held=False,stale=False,blocked=0,
              standard=dict(window=.25,week=.01),simulated=dict(window=.29,week=.02),
              week_capacity=[400,50],full_window=620,weekly_reserve=4,window_reserve=10,
              paid_history_n=2,live=[dict(slot=i,window=50,week=20,week_end=99,window_end=45) for i in (1,2)],
              sparse=[])
    assert '没有尚待启动的 Val' in as_text(data)
    data['pending']=[dict(key='k29-4p7.r2',typical=600,forecast=1068,min_peak=624,previous=1,ready_source=True)]
    text=as_text(data)
    assert '最小模拟峰值 624 仍超量' in text and '可能需要等到下周' in text
    data['pending']*=2
    with pytest.raises(ValueError):as_text(data)
