"""Print only anonymous cadence and budget summaries, with no credentials."""
from layout import Run, ALL, ENTERED, read
from window_plan import timing, span, WINDOW
import math,json
import budgeting

def base():
    results={}
    for r in ALL:
        if r.rep==1 or r.key==ENTERED or (r.fresh and (r.meta/'val.quota.json').is_file()):
            value=timing(r)
            calls=read(r.meta/'val.usage.json')['model_calls'] if r.fresh else budgeting.usage(r)['model_calls']
            results[r.key]=dict(points=value,calls=calls)
    return results

def assess(data,price,key='k29-4p7',rep=2):
    runs=[data[key+'.r'+str(n)] for n in range(1,rep)]
    needed=math.ceil(1.22*max(360,max(r['calls'] for r in runs)))+1
    usable=int(90/price)*2
    if usable>=needed:
        return dict(price=price,single=True,full=usable,budget=needed)
    options=[]
    for seconds in range(600,WINDOW+1,300):
        rows=[dict(slot=i,at=0,window=100,week=90,window_end=seconds,week_end=600000) for i in (1,2)]
        estimate=span(rows,needed,0,price,.02,[r['points'] for r in runs])
        if estimate and estimate['allow']:
            options.append([int(seconds/60),estimate['max_current'],estimate['max_later']])
    return dict(price=price,single=False,full=usable,budget=needed,
                first=options[:1],last=options[-1:],feasible_5m_steps=len(options))

if __name__=='__main__':
    data=base()
    print(json.dumps([assess(data,p) for p in (.15,.20,.225,.25,.26,.27,.28,.30,.32,.35,.40)]))
