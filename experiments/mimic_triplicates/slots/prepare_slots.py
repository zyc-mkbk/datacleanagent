"""Build a new immutable scheduling directory. Never modify the application or a deployed controller."""
import hashlib
import os
from pathlib import Path
import shutil
import sys
import tempfile

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'admission'))
from prepare import revise, digest, replace_once, CORE, MAIN

CODE='ops_slots'
CORE_FILES=CORE|{'round_slots.py'}


def build(folder):
    folder=Path(folder).resolve()
    folder.mkdir(mode=0o700,parents=True,exist_ok=False)
    out=folder/CODE
    out.mkdir(mode=0o700)
    with tempfile.TemporaryDirectory() as tmp:
        prior=Path(tmp)/'stage'
        revise(prior)
        for marker in ('ops_span.sha256','manager_span.sha256'):
            pin=ROOT/'admission'/marker
            if digest(pin)!=digest(prior/marker):
                raise RuntimeError('previous version does not match')
        for p in (prior/'ops_span').iterdir():
            shutil.copyfile(p,out/p.name)
    shutil.copyfile(HERE/'round_slots.py',out/'round_slots.py')
    for path in out.iterdir():
        s=path.read_text()
        if path.name=='budgeting.py':
            s=replace_once(s,'def forecast(run,rows,rate,ts=None):','def direct(run,rows,rate,ts=None):')
            s=replace_once(s,'def order(candidates,rows,rate,ts=None):','''def forecast(run,rows,rate,ts=None):
    from round_slots import fallback
    instant=time.time() if ts is None else ts
    baseline=direct(run,rows,rate,instant)
    return fallback(run,baseline,rows,rate,instant)

def order(candidates,rows,rate,ts=None):''')
            s=replace_once(s,"    winner=next((p['run'] for p in proposals if p['allow']),None)",
                              """    picked=[p for p in proposals if p['allow']]
    # Keep the original priority whenever an unmodified admission works.
    rank={'late_handoff':1,'round_spacing':2}
    winner=min(picked,key=lambda p:(rank.get(p.get('method'),0),p.get('minimum_turn_gap',0)))['run'] if picked else None""")
        elif path.name=='archive.py':
            s=replace_once(s,"'val.cost.json','test.process.json'","'val.cost.json','val.boundaries.json','val.intervals.json','test.process.json'")
            s=replace_once(s,"for marker in ('ops_span.sha256'", "for marker in ('ops_slots.sha256','manager_slots.sha256','ops_span.sha256'")
        elif path.name in ('layout.py','validation.py'):
            s=replace_once(s,"JOB/'ops_span.sha256'","JOB/'ops_slots.sha256'")
            if path.name=='validation.py':
                s=replace_once(s,"result,signal=asyncio.run(run_with_terminal_signals(GraphValidationRunner(cfg).run(",
                    """from round_slots import make_runner, record as note_rounds
        validation=make_runner(GraphValidationRunner,cfg,decision)
        result,signal=asyncio.run(run_with_terminal_signals(validation.run(""")
                s=replace_once(s,"        budgeting.snapshot(run)","        budgeting.snapshot(run)\n        note_rounds(run,validation.worker)")
        elif path.name=='runner.py':
            s=replace_once(s,"JOB/'manager_span.sha256'","JOB/'manager_slots.sha256'")
        elif path.name=='run-batch.sh':
            s=replace_once(s,'$job/manager_span.sha256','$job/manager_slots.sha256')
            s=replace_once(s,'$job/ops_span/runner.py','$job/ops_slots/runner.py')
        if path.suffix=='.py':
            compile(s,str(path),'exec')
        path.write_text(s)
    if {p.name for p in out.iterdir()}!=CORE_FILES|MAIN|{'status.py'}:
        raise RuntimeError('unplanned source')
    for name,parts in [('ops_slots.sha256',CORE_FILES),('manager_slots.sha256',MAIN|{'status.py'})]:
        (folder/name).write_text(''.join(digest(out/f)+'  '+f+'\n' for f in sorted(parts)))


if __name__=='__main__':
    os.umask(0o077)
    build(sys.argv[1])
