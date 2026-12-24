"""MiniMax M Plan: admission and per-request checks, using only official quota metadata.

A 5 h remainder and a weekly remainder are two constraints on one account,
not two pools. Each account is charged independently. No secrets in receipts.
"""
import asyncio
import concurrent.futures
import http.client
import json
import math
import sys
import time
from urllib.parse import urlsplit

HOST='api.minimaxi.com'
PATH='/v1/token_plan/remains'
WINDOW_RESERVE=10
WEEK_RESERVE=4
CACHE_AGE=90
CACHE_REQUESTS=6

def supported(base,model,keys):
    u=urlsplit(base)
    return (u.scheme=='https' and u.hostname==HOST and u.port in (None,443)
            and u.username is None and u.password is None and not u.query and not u.fragment
            and model.casefold()=='minimax-m3' and len(keys)==2 and len(set(keys))==2
            and all(isinstance(k,str) and k.strip() for k in keys))

def parse(response,slot,now):
    if response['base_resp']['status_code']!=0:
        raise ValueError('quota API error')
    row,=[r for r in response['model_remains'] if r['model_name']=='general']
    out={'slot':slot,'at':int(now)}
    for k,start,end,field in (('window','start_time','end_time','current_interval_remaining_percent'),
                              ('week','weekly_start_time','weekly_end_time','current_weekly_remaining_percent')):
        a,b=row[start]/1000,row[end]/1000
        p=row[field]
        if not (type(p) in (float,int) and 0<=p<=100 and a-10<=now<b
                and (0<b-a<=3600*(6 if k=='window' else 8*24))):
            raise ValueError('stale or incomplete quota data')
        out[k]=float(p)
        out[k+'_end']=int(b)
    return out

def fetch(slot,key):
    conn=http.client.HTTPSConnection(HOST,timeout=10)
    try:
        conn.request('GET',PATH,headers={'Authorization':'Bearer '+key,'Content-Type':'application/json'})
        res=conn.getresponse()
        if res.status==200:
            return parse(json.loads(res.read(500000)),slot,time.time())
        return {'slot':slot,'error':'http_'+str(res.status)}
    except Exception as ex:
        return {'slot':slot,'error':type(ex).__name__}
    finally:
        conn.close()

def query(keys):
    if len(keys)!=2 or len(set(keys))!=2:
        raise ValueError('two separate subscriptions required')
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        return list(pool.map(fetch,(1,2),keys))

def usable(row,now):
    return ('error' not in row and row['at']-10<=now<min(row['window_end'],row['week_end'])
            and now-row['at']<=CACHE_AGE and row['window']>WINDOW_RESERVE and row['week']>WEEK_RESERVE)

def capacity(row,now,window_cost,week_cost):
    if not usable(row,now):
        return 0
    return math.floor(min((row['window']-WINDOW_RESERVE)/window_cost,(row['week']-WEEK_RESERVE)/week_cost))

def admit(rows,projected,now,window_cost=.17,week_cost=.024):
    # Estimated *percentage points per call*, not provider limits or a token conversion.
    # Even if a reset is minutes away, never award credit before actually seeing it.
    if not all(math.isfinite(n) and n>0 for n in (projected,window_cost,week_cost)):
        raise ValueError('invalid forecast')
    available=[capacity(r,now,window_cost,week_cost) for r in rows]
    complete=len(rows)==2 and sorted(r['slot'] for r in rows)==[1,2] and all('error' not in r for r in rows)
    return dict(allow=complete and sum(available)>=projected,accounts_ok=complete,
                projected_calls=projected,available_estimate=available,window_cost=window_cost,week_cost=week_cost)

def rank(rows,now,last,cooldown):
    def priority(r):
        # Prefer balanced weekly reserves. Avoid switching on every one-point fluctuation.
        return min(r['window']-WINDOW_RESERVE,(r['week']-WEEK_RESERVE)*6)+.45*r['week']+(6 if r['slot']==last+1 else 0)
    # fetch() returns only slot and error on a failed quota lookup.
    # Filter before priority() reads the balances. Empty means hold and re-query.
    eligible = [r for r in rows if usable(r,now) and cooldown.get(r['slot']-1,0)<=now]
    return [r['slot']-1 for r in sorted(eligible,key=priority,reverse=True)]

def delay(rows,now,cooldown):
    timers=[300.]
    for r in rows:
        if 'error' in r:
            timers.append(30.)
        else:
            timers.extend([r['window_end']-now+3,r['week_end']-now+3])
    timers.extend(until-now+1 for until in cooldown.values() if until>now)
    return min(300,max(4,min(timers)))

class PlanBudget:
    def __init__(self):
        self.rows=[]
        self.used=0
        self.requests=0
        self.cooldown={}
        self.refresh=True
        self.lock=asyncio.Lock()
        self.chosen=None

    def record(self,stage,slot=None):
        data=dict(at=int(time.time()),stage=stage,issued=self.requests,slot=slot,rows=self.rows)
        # No prompts, requests, personal data, raw response bodies, or API keys.
        print('DCA_PLAN_V1 '+json.dumps(data,separators=(',',':')),file=sys.stderr,flush=True)

    def rejected(self,number,exc):
        self.refresh=True
        if getattr(exc,'status_code',None) in (402,429):
            self.cooldown[number]=time.time()+65

    async def order(self,keys,last):
        async with self.lock:
            while True:
                now=time.time()
                if (self.refresh or self.used>=CACHE_REQUESTS or not self.rows or
                        any('error' in r or now-r['at']>=CACHE_AGE or now>=min(r['window_end'],r['week_end'])
                            for r in self.rows)):
                    self.rows=await asyncio.to_thread(query,keys)
                    self.used=0
                    self.refresh=False
                    now=time.time()
                    self.record('sample')
                order=rank(self.rows,now,last if self.chosen is not None else -1,self.cooldown)
                if order:
                    self.requests+=1
                    self.used+=1
                    if order[0]!=self.chosen:
                        self.chosen=order[0]
                        self.record('choose',order[0]+1)
                    if any(r.get('window',0)<20 or r.get('week',0)<7 for r in self.rows):
                        self.refresh=True
                    return order
                self.record('hold')
                self.refresh=True
                await asyncio.sleep(delay(self.rows,now,self.cooldown))

