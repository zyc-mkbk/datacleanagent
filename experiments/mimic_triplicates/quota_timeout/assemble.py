"""Build the next isolated windows-based queue revision. The original is never patched on disk."""
import hashlib,os,shutil,sys
from pathlib import Path
from create_guard import ORIG,build as new_guard
D=Path(__file__).resolve().parent
ROOT=D.parent
PREV=ROOT/'slotstage1'
OLD_OPS='d7c310a82125ac91333fc3cb25aed0761f8de1768f0a6c9d0dad5959822ac901'
OLD_MGR='8863632a18cad92d3aa3774e1da91cc7b597677f52f246a2da099d67be31bb86'

def replace(s,a,b):
    if s.count(a)!=1:raise ValueError('unexpected pinned source for '+a)
    return s.replace(a,b)
def sha(p):
    if p.resolve()!=p or not p.is_file():raise ValueError('expected a regular file')
    return hashlib.sha256(p.read_bytes()).hexdigest()
def build(root):
    root.mkdir(mode=0o700)
    target=root/'ops_guard'
    target.mkdir(mode=0o700)
    modules={}
    for area,pin in [('ops',OLD_OPS),('manager',OLD_MGR)]:
        index=PREV/(area+'_slots.sha256')
        assert sha(index)==pin
        for line in index.read_text().splitlines():
            h,name=line.split('  ')
            src=PREV/'ops_slots'/name
            assert sha(src)==h and name not in modules
            modules[name]=area
            s=src.read_text()
            if name=='plan_budget.py':
                s=new_guard(src)[0]
                assert s==(D/name).read_text()
            elif name=='layout.py':
                s=replace(s,'else "app")','else "app_guard")')
                s=replace(s,"(APP,JOB/'app.sha256'),(OPS,JOB/'ops_slots.sha256')",
                          "(APP,JOB/'app_guard.sha256'),(OPS,JOB/'ops_guard.sha256')")
            elif name=='validation.py':
                s=replace(s,"release=digest(JOB/'app.sha256'),ops=digest(JOB/'ops_slots.sha256')",
                          "release=digest(JOB/'app_guard.sha256'),ops=digest(JOB/'ops_guard.sha256')")
            elif name=='runner.py':
                s=replace(s,"JOB/'manager_slots.sha256'","JOB/'manager_guard.sha256'")
                s=replace(s,"    if record['exit']!=0:\n        return 'failed'", """    if record['exit']!=0:
        if phase=='val' and record['exit']==1:
            from early_stop import recovered
            if recovered(r):
                return 'done'
        return 'failed'""")
            elif name=='replay.py':
                s=replace(s,'from inputs import verify','from inputs import verify\nfrom early_stop import KEY as SHORT_RUN, recovered')
                s=replace(s,"    else:\n        receipt=read(run.meta/'val.exit.json')", """    elif run.key==SHORT_RUN:
        need(recovered(run,deep=True),'unverified ninth round post-Val recovery')
    else:
        receipt=read(run.meta/'val.exit.json')""")
                s=replace(s,"(OLD_RELEASE/'app' if run.key==ENTERED else APP)",
                          "(OLD_RELEASE/'app' if run.key==ENTERED else JOB/'app' if run.key==SHORT_RUN else APP)")
            elif name=='report.py':
                s=replace(s,"FLAGS={'k29-1p6.r1'", """FLAGS={'k29-1p6.r2':'第 10 轮查余额超时后提前结束。按原选优记录冻结第 9 轮并完整复核。用量含中断轮。Val 错误指标保留第 9 轮当时反馈，另存冻结重放指标。',
       'k29-1p6.r1'""")
            elif name=='archive.py':
                s=replace(s,"'val.boundaries.json','val.intervals.json',",
                    "'val.boundaries.json','val.intervals.json','val.interrupted.json','val.recovery.json','val.recovery.process.json',")
                s=replace(s,"for marker in ('ops_slots.sha256',",
                    "for marker in ('ops_guard.sha256','manager_guard.sha256','app_guard.sha256','ops_slots.sha256',")
            elif name=='run-batch.sh':
                s=replace(s,'cd "$job/app"','cd "$job/app_guard"')
                s=replace(s,'manager_slots.sha256','manager_guard.sha256')
                s=replace(s,'ops_slots/runner.py','ops_guard/runner.py')
            if name.endswith('.py'):compile(s,name,'exec')
            (target/name).write_text(s)
    shutil.copyfile(D/'k29/early_stop.py',target/'early_stop.py')
    modules['early_stop.py']='ops'
    for area in ('ops','manager'):
        (root/(area+'_guard.sha256')).write_text(''.join(sha(target/n)+'  '+n+'\n' for n in sorted(modules) if modules[n]==area))
    assert sha(target/'plan_budget.py')=='934fb7dd48cfc73a5c7a0754158cde18d8d69b2234c22cfe16f365f3f51757c8'
    return target
if __name__=='__main__':
    os.umask(0o077)
    build(Path(sys.argv[1]).resolve())
