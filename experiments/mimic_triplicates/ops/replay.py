"""Offline handoff. A crash after the first exclusive reservation is NEVER retried by the queue."""
import asyncio
import fcntl
import json
import math
import os
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from layout import (Run, JOB, APP, OPS, BASE, LOG, OLD_RELEASE, ENTERED, need, save, read,
                    digest, now, capacity, shaobj, integrity, private)
from inputs import verify

def unreserved(run):
    need(run.rep>1,'historical results are read-only')
    for p in [run.test,run.host/'test_reservation.json',run.host/'script_test_reservation.json',
              run.bundle/'val/host/test_reservation.json',run.meta/'launch.json',run.meta/'archive.json']:
        need(not os.path.lexists(p),'existing Test reservation or attempt')

def eligible(run):
    unreserved(run)
    if run.key==ENTERED:
        qa=OLD_RELEASE/'qa'
        need((qa/'exit.code').read_text().strip()=='0' and (qa/'ended_at').stat().st_size,'legacy Val still running or failed')
        need(digest(OLD_RELEASE/'config.json')==digest(run.exp/'config.json'),'wrong Val configuration')
    else:
        receipt=read(run.meta/'val.exit.json')
        need(receipt['exit']==0 and receipt['run']==run.key and receipt['sha256']==digest(run.host/'run_report.json'),'missing successful Val exit')
        need(receipt['config']==digest(run.exp/'config.json'),'Val settings changed')

def selected(report,selection,check):
    matches=[r for r in selection['combinations'] if r['best'] is True]
    need(len(matches)==1,'ambiguous winner')
    row=matches[0]
    need(row['withdrawn'] is False and row['replay_failed'] is False and
         report['status']=='SUCCESS_REPRODUCIBLE' and row['round']==report['selected_code_round']==check['selected_code_round']
         and report['best_score']==report['reproducible_score']==row['score']
         and math.isfinite(row['score']) and 0<=row['score']<=1,'wrong Val winner')
    need(report['standalone_identical'] is True and check['identical'] is True
         and report['standalone_check']==check['status']=='PASS'
         and report['code_sha256']==row['code_sha256']==check['code_sha256']
         and report['model_sha256']==row['model_sha256'],'unverified standalone workflow')
    return row

def winner(run):
    from agent.test_harness import _GraphBinding
    from workflow.graph_replay import tree_sha256
    eligible(run)
    host=run.host
    manifest=read(host/'run_manifest.json')
    c=manifest['configuration']
    pins=run.pins
    need(manifest['mode']=='graph_adaptive_val' and manifest['error_metrics_scope']=='final'
         and c['benchmark_profile']==run.profile and Path(c['experiment_dir'])==host.parent
         and Path(c['project_root'])==(OLD_RELEASE/'app' if run.key==ENTERED else APP)
         and manifest['prompt_sha256']==digest(run.exp/'prompt.md')==pins['prompt_sha256']
         and all(manifest[n]==pins[n] for n in ('initial_model_sha256','train_raw_sha256','validation_raw_sha256'))
         and len(manifest['skills'])==4,'unexpected Val or data source')
    w=read(host/'run_report.json')
    row=selected(w,read(host/'selection.json'),read(host/'standalone_check.json'))
    bundle=host/'reproducible_snapshot'
    need(bundle.resolve()==bundle and Path(w['reproducible_snapshot'])==bundle,'unrelated snapshot')
    bound=_GraphBinding.load(bundle)
    need(bound is not None and bound.identity['model_sha256']==w['model_sha256']
         and bound.identity['frozen_manifest_sha256']==w['frozen_manifest_sha256']
         and bound.identity['code_sha256']==w['code_sha256']==tree_sha256(bundle/'pipeline')
         ==tree_sha256(host/'rounds'/('round_%04d'%row['round'])/'code'),'frozen source changed')
    bound.check_train_input(Path(c['train_raw']))
    return manifest,w,row,bound.identity

def validate_optimization(proof,row):
    need(proof['status'] in ('ADOPTED','ORIGINAL') and proof['source_sha256']==row['code_sha256']
         and proof['selected_sha256']==(proof['candidate_sha256'] if proof['status']=='ADOPTED' else row['code_sha256']),
         'unverified optimization')

def require_offline():
    need(Path.cwd()==APP and os.environ.get('DCA_SKIP_LOCAL_MODEL_CONFIG')=='1' and
         os.environ.get('CUDA_VISIBLE_DEVICES')=='' and not any(k in os.environ for k in
         ('DCA_MODEL_CONFIG','OPENAI_API_KEY','OPENAI_API_KEYS_JSON','MINIMAX_API_KEY','DCA_PLAN_GUARD')),
         'Test requires a credential-free CPU process')

def check_code(run):
    if run.key==ENTERED:
        for directory,pin in [(APP,JOB/'offline-app.sha256'),(OPS,JOB/'offline-ops.sha256'),(JOB,JOB/'offline-pins.sha256')]:
            subprocess.run(['/usr/bin/sha256sum','--quiet','-c',str(pin)],cwd=directory,check=True)
    else:
        integrity()

def reserve(run,record):
    unreserved(run)
    save(run.host/'test_reservation.json',record)
    save(run.bundle/'val/host/test_reservation.json',record)
    save(run.meta/'launch.json',record)

def validate_result(run):
    item=read(run.meta/'launch.json')
    out=run.test/'host'
    report=read(out/'run_report.json')
    m=read(out/'run_manifest.json')
    need(report['status']=='SUCCESS' and report['scored'] is True and report['replay_status']=='SUCCESS'
         and report['test_execution_count']==1 and 0<=report['score']<=1
         and m['frozen_snapshot_sha256']==report['frozen_snapshot_sha256']==item['frozen_snapshot_sha256']
         ==read(out/'test_started.json')['frozen_snapshot_sha256']
         and Path(m['validation_experiment'])==run.bundle/'val'
         and item==read(run.host/'test_reservation.json')==read(run.bundle/'val/host/test_reservation.json')
         and item['source_validation']==str(run.host.parent) and item['test_experiment']==str(run.test),
         'invalid replay receipt')
    return report

def finish(run,dirty,clean):
    from graph.profiles import graph_profile
    from scoring.final import score_final
    report=validate_result(run)
    out=run.test/'host'
    archive=out/'test_result_package/script_reviews.zip'
    with zipfile.ZipFile(archive) as data:
        info=json.loads(data.read('execution.json'))
    need(len(info['result'])==graph_profile(run.profile).targets
         and len(info['repaired'])==len(list((dirty/'raw').rglob('*.csv'))),'incomplete Test tables')
    dest=out/'error_metrics/final.json'
    if dest.exists():
        metrics=read(dest)
    else:
        run.status('test','SCORING_FINAL',score=report['score'])
        metrics=score_final(dirty,clean,evidence=archive)
    need(metrics['status']=='PASS' and metrics['caliber']=='final' and metrics['split']=='test'
         and metrics['native_log_sha256']==digest(dirty/'mimic_native_error_log.csv')
         and metrics['evidence_sha256']==digest(archive),'invalid final metrics')
    if not dest.exists():
        save(dest,metrics)
    g=metrics['groups']['all']
    run.status('test','DONE',score=report['score'],detection_f1=g['detection']['f1'],
               repair_f1=g['repair']['f1'],test_executions=1)
    if not (run.meta/'test.success.json').exists():
        save(run.meta/'test.success.json',dict(run=run.key,at=now(),test=digest(out/'run_report.json'),metrics=digest(dest)))

async def dispatch(run,*,score_only=False):
    require_offline()
    check_code(run)
    from agent.test_harness import TestHarness, TestHarnessConfig
    from agent.linux_graph_sandbox import offline_command
    from workflow.graph_script_preflight import offline, preflight_winner, verify_preflight
    from workflow.graph_replay import tree_sha256
    if score_only:
        validate_result(run)
        c=read(run.host/'run_manifest.json')['configuration']
        verify(run,'test',c)
        return finish(run,Path(c['train_raw']).parents[1]/'test',Path(c['validation_clean_split']).parent/'test')
    run.status('test','VERIFYING_WINNER')
    manifest,report,best,identity=winner(run)
    c=manifest['configuration']
    verify(run,'val',c)
    dirty=Path(c['train_raw']).parents[1]/'test'
    clean=Path(c['validation_clean_split']).parent/'test'
    proof=report.get('script_optimization')
    if run.key==ENTERED and not proof:
        from workflow.graph_prefix import find_sites
        from workflow.graph_optimization import optimize_standalone
        need(not find_sites(run.host/'reproducible_snapshot/pipeline'),'legacy script requires an optimizer review')
        proof=await optimize_standalone(host=run.host,winner=report,inputs={s:Path(c[s+'_raw']) for s in ('train','validation')},timeout=c['replay_timeout_seconds'])
        need(proof.get('reason')=='no_safe_sites' and proof['model_turns']==0,'legacy optimizer mismatch')
    validate_optimization(proof,best)
    run.status('test','PREPARING',selected_round=best['round'],val=best['score'],optimization=proof['status'])
    if not run.bundle.exists():
        pin=await preflight_winner(run.host.parent,run.bundle,lambda stage: run.status('test',stage))
    else:
        pin=read(run.bundle/'preflight_pin.json')
    need(tree_sha256(run.bundle/'script/steps')==proof['selected_sha256'],'unexpected selected script')
    run.status('test','VERIFYING_TEST_INPUTS')
    verify(run,'test',c)
    while True:
        unreserved(run)
        cap=capacity()
        if cap['disk_gib']>55 and cap['ram_gib']>140 and not (JOB/'HOLD').exists():
            break
        run.status('test','WAIT_CAPACITY',**cap)
        await asyncio.sleep(120)
    check_code(run)
    att=verify_preflight(run.bundle,pin,identity)
    need((manifest,report,best,identity)==winner(run),'Val changed during preflight')
    need(run.exp.stat().st_dev==dirty.stat().st_dev==clean.stat().st_dev,'unexpected storage device')
    runner=TestHarness(TestHarnessConfig(APP,run.bundle/'val',att,run.test,dirty/'raw',dirty/'reference',
           Path(c['evaluation_manifest']),7*86400,3*86400),replay_runner=offline,score_sandbox_prefix=offline_command)
    record=dict(test_experiment=str(run.test),mode='standalone_frozen_script',
                frozen_snapshot_sha256=pin['snapshot'],source_frozen_manifest_sha256=identity['frozen_manifest_sha256'],
                source_code_sha256=best['code_sha256'],source_code_round=best['round'],
                selected_script_sha256=proof['selected_sha256'],optimization=proof['status'],
                previous_attempts=0,source_validation=str(run.host.parent),error_metrics_scope='final',
                test_inputs_sha256=shaobj(run.pins['test']),started_at_unix=time.time())
    need(not (JOB/'HOLD').exists(),'paused before reservation')
    reserve(run,record)
    run.status('test','TEST_RUNNING',selected_round=best['round'],val=best['score'],optimization=proof['status'])
    result=await runner.run()
    need(result.status=='SUCCESS' and result.test_execution_count==1 and result.scored,'failed Test')
    finish(run,dirty,clean)

if __name__=='__main__':
    os.umask(0o077)
    run=Run.parse(sys.argv[1])
    need(sys.argv[2:] in ([],['--score-only']) and run.rep>1,'wrong command')
    private(run.meta)
    with (JOB/'test.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            asyncio.run(dispatch(run,score_only=bool(sys.argv[2:])))
        except BaseException as e:
            run.status('test','STOPPED',error=type(e).__name__,reserved=(run.host/'test_reservation.json').exists())
            raise

