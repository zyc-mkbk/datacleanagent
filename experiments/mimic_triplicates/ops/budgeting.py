"""Forecast before each Val, learn quota cost from non-reset spans, never from scores."""
import json
import math
import statistics
import time
from layout import (APP, JOB, LOG, ROOT, ALL, Run, read, optional, need, save, now, environment, oldpair)
from plan_budget import query, supported, admit

def keys():
    from lib.agent_runtime import build_worker_model_environment
    env=build_worker_model_environment('react_planner','MiniMax-M3')
    ks=json.loads(env['OPENAI_API_KEYS_JSON'])
    need(supported(env['OPENAI_API_BASE'],env['MODEL_NAME'],ks) and env.get('DCA_PLAN_GUARD')=='1',
         'two independent M3 subscriptions and active guard required')
    return ks

def live():
    return query(keys())

def usage(run):
    reports=list((run.exp/'val/agent_workdir/.agent_runs').glob('*/run_report.json'))
    need(len(reports)==1,'ambiguous agent sessions')
    report=read(reports[0])
    turns=report['turns']
    need(report['model']['name'].casefold()=='minimax-m3','different model')
    fields=('input_tokens','output_tokens','model_calls','tool_calls','duration_seconds','api_failovers','compactions','tool_errors')
    amounts={field:sum(t.get(field,0) or 0 for t in turns) for field in fields}
    amounts.update(total_tokens=amounts['input_tokens']+amounts['output_tokens'],
                   turns=len(turns),agent_status=report['status'],model=report['model']['name'])
    return amounts

def samples(path):
    if not path.is_file():
        return []
    entries=[]
    with path.open('rb') as f:
        for line in f:
            if not line.startswith(b'DCA_PLAN_V1 {') or len(line)>1500:
                continue
            try:
                entry=json.loads(line.partition(b' ')[2])
                if entry['stage']!='sample':
                    continue
                # Only numerical counters are allowed in the exported summaries.
                rows=[{k:r[k] for k in ('slot','at','window','week','window_end','week_end')} for r in entry['rows']]
                if sorted(r['slot'] for r in rows)!=[1,2] or any(type(v) not in (int,float) for r in rows for v in r.values()):
                    continue
                if type(entry['issued']) is int and type(entry['at']) is int:
                    entries.append(dict(at=entry['at'],issued=entry['issued'],rows=rows))
            except (KeyError,ValueError,TypeError):
                continue
    return entries

def costs(entries):
    # Other sessions may also charge a key. Aggregate observed drain is an upper estimate.
    out={}
    for axis in ['window','week']:
        charged=0
        calls=0
        for a,b in zip(entries,entries[1:]):
            dt=b['at']-a['at']
            diff=b['issued']-a['issued']
            if dt<0 or dt>600 or diff<=0 or diff>24:
                continue
            ra=sorted(a['rows'],key=lambda r:r['slot'])
            rb=sorted(b['rows'],key=lambda r:r['slot'])
            if any(x[axis+'_end']!=y[axis+'_end'] or y[axis]>x[axis] for x,y in zip(ra,rb)):
                continue
            calls+=diff
            charged+=sum(x[axis]-y[axis] for x,y in zip(ra,rb))
        out[axis]={'calls':calls,'drain':charged}
    return out

def learned():
    history=[]
    for r in ALL:
        if r.fresh and (r.meta/'val.cost.json').is_file():
            history.append(read(r.meta/'val.cost.json'))
    ans={}
    for axis,base,minimum in [('window',.15,.055),('week',.020,.004)]:
        done=sum(h[axis]['calls'] for h in history[-5:])
        used=sum(h[axis]['drain'] for h in history[-5:])
        # Smooth integer percent readings and include a 15 percent uncertainty margin.
        ans[axis]=base if done<150 else max(minimum,round(1.15*(used+base*150)/(done+150),5))
    return ans

def expected(run):
    prior=usage(Run(run.profile,1))['model_calls']
    previous=optional(Run(run.profile,2).meta/'val.usage.json').get('model_calls',0)
    return math.ceil(1.22*max(prior,previous,360))+1

def forecast(run,rows,rate,ts=None):
    req=expected(run)
    return admit(rows,req,ts or time.time(),rate['window'],rate['week'])

def order(candidates,rows,rate,ts=None):
    proposals=[]
    for r in candidates:
        d=forecast(r,rows,rate,ts)
        proposals.append(dict(run=r.key,**d))
    winner=next((p['run'] for p in proposals if p['allow']),None)
    return dict(at=now(),selected=winner,quota=rows,estimates=proposals)

def snapshot(run):
    save(run.meta/'val.usage.json',usage(run),replace=True)
    data=samples(run.host/'worker.log')
    save(run.meta/'val.cost.json',costs(data),replace=True)
    save(run.meta/'val.quota.json',data,replace=True)

