"""For unusually long Vals only, estimate demand around a five-hour reset.

No network calls and no runtime permissions here: all model requests remain
subject to the independent live plan guard. Never trust predicted weekly credit.
"""
import bisect
import datetime as dt
import json
import math
from itertools import accumulate

from plan_budget import WEEK_RESERVE, WINDOW_RESERVE, usable

WINDOW = 5 * 3600
JITTER = 300


def timing(run):
    """Relative seconds only. Prefer metered requests, else historical tool start times."""
    path = run.meta / 'val.quota.json'
    if path.is_file():
        samples = json.loads(path.read_bytes())
        points = []
        issued = 0
        for item in samples:
            current = item['issued']
            if type(current) is not int or current < issued or current > 200000:
                raise ValueError('unexpected request count')
            points.extend([item['at']] * (current-issued))
            issued = current
    else:
        audit, = (run.exp / 'val/agent_workdir/.agent_runs').glob('*/tool_audit.jsonl')
        points = []
        with audit.open() as f:
            for line in f:
                if not line.strip():
                    continue
                started = json.loads(line).get('started_at')
                if started:
                    points.append(dt.datetime.fromisoformat(started).timestamp())
    if len(points) < 10:
        raise ValueError('insufficient timing evidence')
    points.sort()
    return [int(t-points[0]) for t in points]


def profiles(trace):
    if not trace or trace[0]!=0 or any(a>b for a,b in zip(trace,trace[1:])):
        raise ValueError('invalid event sequence')
    # Stress the effect of reducing time spent between Agent calls on faster hardware.
    gaps = [b-a for a,b in zip(trace, trace[1:])]
    for limit in (300,600,1200,None):
        yield list(accumulate((min(delta,limit) if limit else delta for delta in gaps), initial=0))


def demand(offsets, total, first):
    """Allocate the full buffered demand; count uncertain edge events on both sides."""
    end = first
    start = 0
    loads = []
    while start <= offsets[-1]+JITTER:
        count = bisect.bisect_right(offsets,end+JITTER)-bisect.bisect_left(offsets,start-JITTER)
        loads.append(math.ceil(count*total/len(offsets)))
        start, end = end, end+WINDOW
    return loads


def fit(loads, current, fresh, weekly, total):
    """Two independent accounts; check every interval and both slot-specific week limits."""
    if sum(weekly)<max(total,sum(loads)):
        return False
    minimum = [0,0]
    for i,n in enumerate(loads):
        slots = current if i==0 else fresh
        if n>sum(slots):
            return False
        for j in (0,1):
            minimum[j]+=max(0,n-slots[1-j])
    return all(a<=b for a,b in zip(minimum,weekly))


def span(rows, projected, now, window_cost, week_cost, traces):
    # Only handle a task that could never be admitted even with two full windows.
    # The regular cold-start and live guard stay authoritative for smaller tasks.
    if (len(rows)!=2 or sorted(r.get('slot',0) for r in rows)!=[1,2] or
            not all(usable(r,now) for r in rows) or not traces or
            not all(math.isfinite(v) and v>0 for v in (window_cost,week_cost,projected))):
        return None
    ends = [row['window_end'] for row in rows]
    first = min(ends)-now
    if max(ends)-min(ends)>60 or not JITTER<first<=WINDOW:
        return None
    full = [math.floor((100-WINDOW_RESERVE)/window_cost)]*2
    if projected<=sum(full):
        return None
    current = [math.floor((row['window']-WINDOW_RESERVE)/window_cost) for row in rows]
    weekly = [math.floor((row['week']-WEEK_RESERVE)/week_cost) for row in rows]
    scenarios = [demand(offsets,projected,first) for trace in traces for offsets in profiles(trace)]
    return dict(
        allow=all(fit(weights,current,full,weekly,projected) for weights in scenarios),
        method='historical_reset_envelope',
        seconds_to_reset=int(first), max_current=max(s[0] for s in scenarios),
        max_later=max(max(s[1:],default=0) for s in scenarios), cases=len(scenarios),
        projected_calls=projected, current_capacity=current, next_full_estimate=full,
        weekly_capacity=weekly,
    )
