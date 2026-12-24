"""Run exactly one admitted unit in its own sanitized process, with a durable receipt."""
import fcntl
import os
import subprocess
import sys
import time
from layout import (Run, OPS, JOB, APP, LOG, ROOT, need, read, save, optional,
                    now, integrity, private, environment)

def live(pid,key,phase):
    try:
        proc='/proc/%d/'%pid
        with open(proc+'cmdline','rb') as stream:
            args=stream.read().split(b'\0')
        return key.encode() in args and (phase.encode() in args or
            str(OPS/('validation.py' if phase=='val' else 'replay.py')).encode() in args or
            str(OPS/'archive.py').encode() in args)
    except (FileNotFoundError,ProcessLookupError):
        return False

def execute(phase,run):
    need(phase in ('val','test','archive') and run.fresh,'unit must be new')
    private(run.meta)
    integrity()
    fn={'val':'validation.py','test':'replay.py','archive':'archive.py'}[phase]
    out=run.meta/(phase+'.process.json')
    status=optional(out)
    if status:
        need(phase=='val' and status.get('exit')==75 and not os.path.lexists(run.exp),'refusing to repeat a unit')
    if phase=='val':
        need(not os.path.lexists(run.exp) and not (run.meta/'val.start.json').exists(),'previous Val')
    elif phase=='test':
        from replay import eligible
        eligible(run)
    else:
        need((run.meta/'test.success.json').is_file() and not (run.meta/'archive.json').exists(),'not ready to archive')
    env=environment(model=phase=='val',cuda=phase=='val')
    log=LOG/(run.key+'.'+phase+'.log')
    info=dict(run=run.key,phase=phase,start=now(),wrapper=os.getpid(),exit=None)
    save(out,info,replace=bool(status))
    with log.open('ab',buffering=0) as f:
        try:
            process=subprocess.Popen([sys.executable,'-Bu',str(OPS/fn),run.key],
                  cwd=APP,env=env,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT)
            info['pid']=process.pid
            save(out,info,replace=True)
            rc=process.wait()
        except BaseException:
            info.update(end=now(),exit=126)
            save(out,info,replace=True)
            raise
    info.update(end=now(),exit=rc)
    save(out,info,replace=True)
    return rc

if __name__=='__main__':
    os.umask(0o077)
    phase=sys.argv[1]
    run=Run.parse(sys.argv[2])
    need(phase in ('val','test','archive'),'bad phase')
    with (JOB/(phase+'.execute.lock')).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        sys.exit(execute(phase,run))

