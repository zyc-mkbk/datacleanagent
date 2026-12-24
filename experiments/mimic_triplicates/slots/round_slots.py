"""Additional, finite admission cases. The normal live account guard always remains in charge."""
import asyncio
import bisect
from datetime import datetime, timezone
from functools import lru_cache
from itertools import accumulate
import json
import math
import time

from plan_budget import CACHE_AGE, WEEK_RESERVE, WINDOW_RESERVE, usable
from window_plan import WINDOW, JITTER, profiles, demand, fit, timing

LATE = 45*60
SPACING = tuple(range(15*60, 41*60, 5*60))


def boundaries(points, ends, counts, max_skew):
    """Align measured round completions to events. Never treat a long API timeout as a boundary."""
    if (not points or len(ends)!=len(counts) or not ends or max_skew<0
            or any(b<a for a,b in zip(points,points[1:]))
            or any(b<=a for a,b in zip(ends,ends[1:]))
            or any(type(n) is not int or n<=0 for n in counts)
            or not all(math.isfinite(x) for x in [*points,*ends])):
        raise ValueError('incomplete turn metadata')
    cuts=[]
    for end,count in zip(ends,accumulate(counts)):
        position=bisect.bisect_right(points,end)
        if not (0<position<len(points) and abs(position-count)<=max_skew
                and (not cuts or cuts[-1]<position)):
            raise ValueError('ambiguous turn timing')
        cuts.append(position)
    return cuts


def meter_boundaries(run):
    """Save just numeric offsets before a finished Val is compacted."""
    samples=json.loads((run.meta/'val.quota.json').read_bytes())
    points=[]
    for s in samples:
        if not len(points)<=s['issued']<=200000:
            raise ValueError('invalid request count')
        points.extend([s['at']]*(s['issued']-len(points)))
    result=json.loads((run.meta/'val.usage.json').read_bytes())
    ends=[]
    counts=[]
    for i in range(1,result['turns']):
        p=run.host/'rounds'/f'round_{i:04d}'/'round.json'
        ends.append(p.stat().st_mtime)
        counts.append(json.loads(p.read_bytes())['agent']['model_calls'])
    return dict(events=len(points),cuts=boundaries(points,ends,counts,24))


def historical_cuts(run, trace):
    if run.rep>1:
        record=json.loads((run.meta/'val.boundaries.json').read_bytes())
        if record['events']!=len(trace):
            raise ValueError('meter trace mismatch')
        return record['cuts']
    folder,=(run.exp/'val/agent_workdir/.agent_runs').glob('*/run_report.json')
    points=[]
    with folder.with_name('tool_audit.jsonl').open() as stream:
        for line in stream:
            if not line.strip():
                continue
            when=json.loads(line).get('started_at')
            if when:
                stamp=datetime.fromisoformat(when)
                # The initial agent worker wrote UTC with no timezone designator.
                points.append((stamp if stamp.tzinfo else stamp.replace(tzinfo=timezone.utc)).timestamp())
    points.sort()
    if not points or [int(t-points[0]) for t in points]!=trace:
        raise ValueError('historical event trace mismatch')
    turns=json.loads(folder.read_bytes())['turns']
    counts=[t['tool_calls'] for t in turns[:-1]]
    ends=[(run.host/'rounds'/f'round_{i:04d}'/'round.json').stat().st_mtime for i in range(1,len(turns))]
    return boundaries(points,ends,counts,8)


def spaced(trace, cuts, gap):
    if (not cuts or any(type(i) is not int or not 0<i<len(trace) for i in cuts)
            or list(cuts)!=sorted(set(cuts)) or gap not in SPACING):
        raise ValueError('bad spacing')
    places=set(cuts)
    for profile in profiles(trace):
        delta=(max(gap,b-a) if i in places else b-a for i,(a,b) in enumerate(zip(profile,profile[1:]),1))
        yield list(accumulate(delta,initial=0))


@lru_cache(maxsize=32)
def peak(curves, count):
    # Diagnostic only. The live forecast is still recomputed with exact time and both balances.
    return min(max(max(demand(p,count,60*m)) for p in curves) for m in range(6,301))


def plan(rows, total, now, price, weekly_price, traces, get_cuts):
    if (len(rows)!=2 or sorted(r.get('slot',0) for r in rows)!=[1,2] or not traces
            or not all(math.isfinite(x) and x>0 for x in (price, weekly_price, total))
            or not all('error' not in r and r['at']-10<=now<min(r['window_end'],r['week_end'])
                       and now-r['at']<=CACHE_AGE and 0<=r['week']<=100 and 0<=r['window']<=100 for r in rows)):
        return None
    ends=[r['window_end'] for r in rows]
    first=min(ends)-now
    if max(ends)-min(ends)>60 or not JITTER<first<=WINDOW:
        return None
    flags=[usable(r,now) for r in rows]
    capacity=math.floor((100-WINDOW_RESERVE)/price)
    if not any(flags) or capacity<1:
        return None
    # A depleted slot contributes zero even in predicted future windows, until its reset is observed.
    standard=total<=2*capacity
    if (standard and first>LATE) or (not standard and not all(flags)):
        return None
    safety=.9 if standard else 1.
    current=[math.floor((r['window']-WINDOW_RESERVE)*safety/price) if ok else 0 for r,ok in zip(rows,flags)]
    fresh=[capacity if ok else 0 for ok in flags]
    weekly=[math.floor((r['week']-WEEK_RESERVE)/weekly_price) if ok else 0 for r,ok in zip(rows,flags)]
    if sum(weekly)<total or sum(current)==0:
        return None
    def enough(curves, minimum, unconstrained):
        cases=[demand(p,total,first) for p in curves]
        if not cases or not all(fit(x,current,fresh,weekly,total) for x in cases):
            return None
        return dict(allow=True,method='late_handoff' if not minimum else 'round_spacing',
                    seconds_to_reset=int(first),current_capacity=current,next_full_estimate=fresh,
                    weekly_capacity=weekly,minimum_turn_gap=minimum,unpaced_peak=unconstrained,
                    cases=len(cases),max_current=max(c[0] for c in cases),
                    max_later=max(max(c[1:],default=0) for c in cases))
    curves=tuple(tuple(t) for trace in traces for t in profiles(trace))
    if standard:
        return enough(curves,0,None)
    unpaced=peak(curves,total)
    if unpaced<=2*capacity:
        return None
    bounds=get_cuts()
    if len(bounds)!=len(traces):
        return None
    for gap in SPACING:
        candidate=enough([p for trace,cuts in zip(traces,bounds) for p in spaced(trace,cuts,gap)],gap,unpaced)
        if candidate:
            return candidate
    return None


def fallback(run, baseline, rows, rate, now):
    if baseline['allow'] or not baseline['accounts_ok']:
        return baseline
    try:
        from layout import Run
        size=baseline['projected_calls']
        if size<=2*math.floor((100-WINDOW_RESERVE)/rate['window']) and min(r['window_end'] for r in rows)-now>LATE:
            return baseline
        earlier=[Run(run.profile,i) for i in range(1,run.rep)]
        traces=[timing(r) for r in earlier]
        def markers():
            return [historical_cuts(r,p) for r,p in zip(earlier,traces)]
        check=plan(rows,size,now,rate['window'],rate['week'],traces,markers)
        return {**baseline,**check} if check else baseline
    except (OSError,ValueError,TypeError,IndexError,KeyError,OverflowError):
        return baseline


class TurnGate:
    """Host-side gap only, no change to worker messages, model config, per-call checks or output."""
    def __init__(self, inner, gap, clock=time.monotonic, sleep=asyncio.sleep):
        if gap not in SPACING:
            raise ValueError('unexpected interval')
        self.inner=inner
        self.gap=gap
        self.clock=clock
        self.sleep=sleep
        self.finished=None
        self.waits=[]

    async def start(self):
        return await self.inner.start()

    async def close(self):
        return await self.inner.close()

    async def run_turn(self,*args,**kwargs):
        if self.finished is not None:
            entry=self.clock()
            remaining=self.finished+self.gap-entry
            while remaining>0:
                await self.sleep(remaining)
                remaining=self.finished+self.gap-self.clock()
            self.waits.append(dict(before_turn=len(self.waits)+2,natural_seconds=round(entry-self.finished,3),
                                   waited_seconds=round(self.clock()-entry,3)))
            print('DCA_INTERVAL '+json.dumps(self.waits[-1]),flush=True)
        result=await self.inner.run_turn(*args,**kwargs)
        self.finished=self.clock()
        return result


def make_runner(base,cfg,decision):
    gap=decision.get('minimum_turn_gap',0)
    if not gap:
        return base(cfg)
    if decision.get('method')!='round_spacing' or gap not in SPACING:
        raise ValueError('unsupported delay')
    class WithTurnGate(base):
        def _create_worker(self):
            return TurnGate(super()._create_worker(),gap)
    return WithTurnGate(cfg)


def record(run, worker):
    from layout import save
    if isinstance(worker,TurnGate):
        save(run.meta/'val.intervals.json',dict(minimum=worker.gap,intervals=worker.waits))
    try:
        evidence=meter_boundaries(run)
    except (OSError,ValueError,TypeError,IndexError,KeyError,OverflowError):
        # No turn spacing evidence for this case. Never invalidate a completed Val.
        return
    save(run.meta/'val.boundaries.json',evidence)
