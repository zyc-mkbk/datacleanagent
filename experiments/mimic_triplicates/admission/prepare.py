"""Make a separate, auditable dispatch-only revision. Never copy credentials or mutate active files."""
from pathlib import Path
import sys
import shutil
import hashlib
import os

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
CODE='ops_span'
OPS_DIGEST=CODE+'.sha256'
MANAGER_DIGEST='manager_span.sha256'
MAIN={'archive.py','runner.py','report.py','run-batch.sh'}
CORE={'layout.py','execute.py','replay.py','validation.py','inputs.py','plan_budget.py',
      'budgeting.py','install.py','unpack.py','window_plan.py'}

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def replace_once(text,original,new):
    if text.count(original)!=1:
        raise ValueError('unexpected source layout')
    return text.replace(original,new,1)

def revise(folder):
    folder=Path(folder).resolve()
    folder.mkdir(mode=0o700,parents=True,exist_ok=False)
    out=folder/CODE
    out.mkdir(mode=0o700)
    for entry in (ROOT/'SOURCE_SHA256SUMS').read_text().splitlines():
        sha,name=entry.split('  ',1)
        if name.startswith('ops/'):
            source=ROOT/name
            if source.resolve()!=source or source.parent!=ROOT/'ops' or digest(source)!=sha:
                raise ValueError('unrecognized baseline')
            shutil.copyfile(source,out/source.name)
    shutil.copyfile(HERE/'window_plan.py',out/'window_plan.py')
    for path in out.iterdir():
        s=path.read_text()
        if path.name=='budgeting.py':
            s=replace_once(s,'from plan_budget import query, supported, admit',
                'from plan_budget import query, supported, admit, WINDOW_RESERVE\nfrom window_plan import span, timing')
            s=replace_once(s,"history.append(read(r.meta/'val.cost.json'))",
                """history.append(((r.meta/'val.cost.json').stat().st_mtime_ns,read(r.meta/'val.cost.json')))
    history=[item for _,item in sorted(history,key=lambda h:h[0])]""")
            s=replace_once(s,"previous=optional(Run(run.profile,2).meta/'val.usage.json').get('model_calls',0)",
                """previous=0
    if run.rep==3:
        rep2=Run(run.profile,2)
        previous=(optional(rep2.meta/'val.usage.json') or optional(rep2.meta/'result.json')).get('model_calls',0)""")
            s=replace_once(s,"return admit(rows,req,ts or time.time(),rate['window'],rate['week'])",
                """now_s=time.time() if ts is None else ts
    standard=admit(rows,req,now_s,rate['window'],rate['week'])
    if (standard['allow'] or not standard['accounts_ok'] or
        req<=2*math.floor((100-WINDOW_RESERVE)/rate['window'])):
        return standard
    try:
        curves=[timing(Run(run.profile,n)) for n in range(1,run.rep)]
        estimator=span(rows,req,now_s,rate['window'],rate['week'],curves)
    except (OSError,ValueError,TypeError,IndexError,KeyError,OverflowError):
        return dict(standard,method='missing_cadence')
    if estimator is None:
        return standard
    return {**standard,**estimator}""")
        if path.name=='archive.py':
            s=replace_once(s,"    if run.key==ENTERED:\n        for name in ('offline-app.sha256'",
                """    for marker in ('ops_span.sha256','manager_span.sha256','manager.sha256'):
        files['contract/'+marker]=JOB/marker
    if run.key==ENTERED:
        for name in ('offline-app.sha256'""")
        if path.name in ('layout.py','validation.py'):
            s=replace_once(s,"JOB/'ops.sha256'","JOB/'ops_span.sha256'")
        if path.name=='runner.py':
            s=replace_once(s,"JOB/'manager.sha256'","JOB/'manager_span.sha256'")
        if path.name=='run-batch.sh':
            s=replace_once(s,'$job/manager.sha256','$job/manager_span.sha256')
            s=replace_once(s,'$job/ops/runner.py','$job/ops_span/runner.py')
        if path.name=='legacy.sh':
            # This script has already run, and is never a dispatch path in this revision.
            path.unlink()
            continue
        if path.suffix=='.py':
            compile(s,str(path),'exec')
        path.write_text(s)
    extras={p.name for p in out.iterdir()} - MAIN - CORE
    if extras!={'status.py'}:
        raise ValueError('unexpected files: '+str(extras))
    for name,parts in [(OPS_DIGEST,CORE),(MANAGER_DIGEST,MAIN|extras)]:
        (folder/name).write_text(''.join(digest(out/f)+'  '+f+'\n' for f in sorted(parts)))

if __name__=='__main__':
    os.umask(0o077)
    revise(sys.argv[1])
