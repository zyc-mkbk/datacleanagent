"""Read-only replay of numerical timing profiles. No Test files, model or provider requests."""
import json
from layout import Run
import budgeting as b
import round_slots as rw
from window_plan import timing,profiles,demand,fit

def rows(mins,windows):
    return [dict(slot=i+1,at=100,window_end=100+mins*60,week_end=200000,
                 window=windows[i],week=(64,46)[i]) for i in range(2)]


def run(runkey,windows,rate):
    run=Run.parse(runkey)
    old=[Run(run.profile,i) for i in range(1,run.rep)]
    estimates=[timing(u) for u in old]
    req=b.expected(run)
    modes={}
    ref=None
    try:
        ref=[rw.historical_cuts(u,t) for u,t in zip(old,estimates)]
    except (OSError,ValueError,KeyError):
        pass
    def cuts():
        if ref is None:
            return []
        return ref
    for m in range(6,301):
        out=rw.plan(rows(m,windows),req,100,rate['window'],rate['week'],estimates,cuts)
        if out:
            gap=out['minimum_turn_gap']
            for i,trace in enumerate(estimates):
                pts=profiles(trace) if not gap else rw.spaced(trace,ref[i],gap)
                for series in pts:
                    loads=demand(series,req,m*60)
                    assert sum(loads)>=req
                    assert fit(loads,out['current_capacity'],out['next_full_estimate'],out['weekly_capacity'],req)
            modes.setdefault(gap//60,[]).append(m)
    result={str(k):dict(first=min(v),last=max(v),n=len(v)) for k,v in modes.items()}
    return dict(key=runkey,windows=windows,projected=req,cases=result)


if __name__=='__main__':
    rate=b.learned()
    candidates=[('k29-4p7.r2',(100,100)),('k29-4p7.r2',(85,0)),('n18-1p6.r2',(86,0)),
                ('n18-1p6.r2',(86,21)),('i48-1p6.r3',(65,0)),('icu5000-1p6.r2',(86,0))]
    result=dict(rate=rate,cases=[run(k,w,rate) for k,w in candidates])
    print(json.dumps(result))
