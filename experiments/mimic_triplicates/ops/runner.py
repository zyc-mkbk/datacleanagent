"""Finite batch executor for the 16 remaining, named validation-to-test handoffs.

One model/GPU Val, one offline Test, one low priority archive. No discovery of
arbitrary jobs, no recurring jobs, no restart of a reserved Test.
"""
import fcntl
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from layout import (ALL, APP, BATCH, BASE, ENTERED, JOB, LOG, OLD_RELEASE, OPS, ROOT,
                    Run, capacity, gpu, digest, integrity, environment, need, now, read, optional, save)
from execute import live
import budgeting
import report

def status(r,phase):
    if r.key==ENTERED:
        if phase=='val':
            return 'done'
        if phase=='test':
            p=LOG/(r.key+'.test.exit')
            if p.is_file():
                return 'done' if p.read_text().strip()=='0' and (r.meta/'test.success.json').is_file() else 'failed'
            return 'active' if (r.meta/'test.json').exists() else 'investigate'
    record=optional(r.meta/(phase+'.process.json'))
    marker={'val':'val.exit.json','test':'test.success.json','archive':'archive.json'}[phase]
    if not record:
        if phase=='val' and r.exp.exists():
            return 'investigate'
        if phase=='test' and any(p.exists() for p in (r.test,r.host/'test_reservation.json',r.meta/'launch.json')):
            return 'investigate'
        if phase=='archive' and (r.meta/marker).exists():
            return 'done'
        return 'pending'
    if record.get('exit') is None:
        if any(live(record[k],r.key,phase) for k in ('wrapper','pid') if k in record):
            return 'active'
        return 'investigate'
    if phase=='val' and record['exit']==75 and not r.exp.exists():
        return 'pending'
    if record['exit']!=0:
        return 'failed'
    return 'done' if (r.meta/marker).is_file() else 'investigate'

def state():
    return {r.key:{p:status(r,p) for p in ('val','test','archive')} for r in BATCH}

def options(state,phase):
    if any(v[phase]=='active' for v in state.values()):
        return []
    choices=[]
    for r in BATCH:
        st=state[r.key]
        if st[phase]!='pending':
            continue
        if phase=='test' and st['val']=='done':
            choices.append(r)
        elif phase=='val' and r.fresh and (r.rep==2 or state[Run(r.profile,2).key]['test']=='done'):
            choices.append(r)
        elif phase=='archive' and st['test']=='done':
            choices.append(r)
    return choices

def start(phase,r):
    need(status(r,phase)=='pending' and not (JOB/'HOLD').exists(),'unit unavailable')
    single=r.key==ENTERED
    if single:
        need(phase=='archive','legacy training and test already dispatched')
    args=[sys.executable,'-Bu',str(OPS/'archive.py'),r.key] if single else [
          sys.executable,'-Bu',str(OPS/'execute.py'),phase,r.key]
    with (LOG/(r.key+'.'+phase+'.wrapper.log')).open('ab') as f:
        p=subprocess.Popen(args,cwd=APP,env=environment(),stdin=subprocess.DEVNULL,
                           stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
    if single:
        save(r.meta/'archive.process.json',dict(run=r.key,phase='archive',wrapper=p.pid,start=now(),exit=None))
    print(now(),'START',phase,r.key,p.pid,flush=True)
    return p

def heartbeat():
    current=state()
    info={}
    for run in BATCH:
        st=current[run.key]
        if 'active' not in st.values():
            continue
        view={}
        if st['val']=='active':
            view['val']=optional(run.meta/'val.json').get('stage')
            view['round']=len(list((run.host/'rounds').glob('round_*')))
            try:
                chosen=next((a for a in optional(run.host/'selection.json').get('combinations',[]) if a.get('best')),None)
                if chosen:
                    view.update(best_round=chosen['round'],best_score=chosen['score'])
            except (OSError,KeyError,ValueError):
                pass
        if st['test']=='active':
            view['test']=optional(run.meta/'test.json').get('stage')
        if st['archive']=='active':
            view['archive']=optional(run.meta/'pack.json').get('stage')
        info[run.key]=view
    return current,info

def check_specs():
    integrity()
    subprocess.run(['/usr/bin/sha256sum','--quiet','-c',str(JOB/'manager.sha256')],cwd=OPS,check=True)
    need(Path.cwd()==APP and len(ALL)==24 and len(BATCH)==16,'unexpected registration')
    need(len(set(r.exp for r in ALL))==24 and len(set(r.test for r in ALL))==24,'duplicate registration')
    need((OLD_RELEASE/'qa/exit.code').read_text().strip()=='0','legacy Val pending or failed')

def drive():
    check_specs()
    done=report.export()
    last_total=done['completed']
    last_estimate=0
    children={}
    issues={}
    last=None
    while True:
        for phase,(r,child) in list(children.items()):
            rc=child.poll()
            if rc is None:
                continue
            del children[phase]
            name=r.key+'.'+phase
            print(now(),'EXIT',phase,r.key,rc,flush=True)
            if r.key==ENTERED:
                path=r.meta/'archive.process.json'
                save(path,{**read(path),'end':now(),'exit':rc},replace=True)
            if rc not in (0,75):
                issues[name]=dict(at=now(),exit=rc)
        states,detail=heartbeat()
        total=8+sum((r.meta/'test.success.json').is_file() for r in BATCH)
        if total!=last_total:
            done=report.export()
            last_total=done['completed']
        blocked=[key+'.'+p for key,st in states.items() for p,s in st.items() if s in ('failed','investigate')]
        paused=(JOB/'HOLD').exists()
        cap=capacity()
        current=dict(at=now(),pid=os.getpid(),completed=last_total,target=24,active=detail,states=states,
                     held=paused,blocked=blocked,issues=issues,**cap)
        save(ROOT/'queue.json',current,replace=True)
        if (detail,blocked,paused)!=last:
            print(now(),'PROGRESS',last_total,detail,blocked,paused,flush=True)
            last=(detail,blocked,paused)
        if all(s['archive']=='done' for s in states.values()) and not children:
            data=report.export()
            need(data['complete_groups']==8 and data['completed']==24,'incomplete final reconciliation')
            save(ROOT/'complete.json',dict(at=now(),groups=8,completed=24,results=digest(ROOT/'summary/progress.json')))
            return 0
        if not paused:
            # Start the independent Test first. Quota lookups must not delay it.
            for phase in ('test','val','archive'):
                possible=[r for r in options(states,phase) if r.key+'.'+phase not in issues]
                if phase in children or not possible:
                    continue
                candidate=possible[0]
                if phase=='test' and (cap['disk_gib']<60 or cap['ram_gib']<150):
                    continue
                if phase=='archive' and cap['disk_gib']<50:
                    continue
                if phase=='val':
                    if (time.monotonic()-last_estimate<150 or cap['disk_gib']<95 or cap['ram_gib']<150
                        or gpu()[1]<18000 or os.getloadavg()[0]>max(60,len(os.sched_getaffinity(0))*.90)):
                        continue
                    last_estimate=time.monotonic()
                    checks=budgeting.order(possible,budgeting.live(),budgeting.learned())
                    save(JOB/'quota/latest.json',checks,replace=True)
                    if not checks['selected']:
                        continue
                    candidate=Run.parse(checks['selected'])
                    save(JOB/'quota'/(candidate.key+'.json'),checks,replace=True)
                check_specs()
                if (JOB/'HOLD').exists():
                    break
                children[phase]=(candidate,start(phase,candidate))
        if not children and not detail and not any(options(states,p) for p in ('val','test','archive')):
            return 2
        time.sleep(25)

if __name__=='__main__':
    os.umask(0o077)
    with (JOB/'driver.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        sys.exit(drive())

