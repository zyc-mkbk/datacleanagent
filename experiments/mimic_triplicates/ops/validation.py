"""One independent graph Val at a time. Only reused graph artifacts are shared."""
import asyncio
import dataclasses
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
import traceback

from layout import (APP,BASE,JOB,LOG,ROOT,TEMP,OLD_RELEASE,Run,read,save,digest,need,now,
                    private,gpu,capacity,integrity,optional)
import budgeting
import inputs

def link_cache(original,staging):
    need(original.parent==BASE/'graph_cache' and original.resolve()==original and
         staging.resolve()==staging and staging.parent.parent==TEMP,'invalid cache roots')
    private(staging)
    # _entry verifies digests; existing entries are opened read-only. Only our
    # private directory receives fresh locks, new features and derived predictions.
    for split in ('train','validation','repaired'):
        for kind in ('features','predictions'):
            for item in sorted((original/split/kind).glob('*/cache_manifest.json')):
                root=item.parent
                if len(root.name)!=64 or any(c not in '0123456789abcdef' for c in root.name):
                    continue
                meta=read(item)
                target=staging/split/kind/root.name
                private(target)
                for name in ['cache_manifest.json',*meta['files']]:
                    src=root/name
                    need(src.resolve()==src and src.is_file() and src.is_relative_to(root)
                         and '..' not in Path(name).parts and not Path(name).is_absolute(),'linked cache files forbidden')
                    dest=target/name
                    dest.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
                    os.link(src,dest)
    for split in ('train','validation'):
        need(any((staging/split/'features').glob('*/cache_manifest.json')),'missing graph or embeddings')

def make_config(run,cache):
    pins=run.pins
    src=Path(pins['source'])
    need(digest(src/'config.json')==pins['config_sha256'] and digest(src/'prompt.md')==pins['prompt_sha256'],
         'historical configuration changed')
    c=read(src/'config.json')
    need(c['benchmark_profile']==run.profile and pins['profile']==run.profile,'different task')
    need({f.parent.name:digest(f) for f in (APP/'skills').glob('*/SKILL.md')}==pins['source_skills'],'skills changed')
    c.update(project_root=str(APP),experiment_dir=str(run.exp/'val'),
             evaluation_manifest=str(APP/'evaluation_manifests'/Path(c['evaluation_manifest']).name),
             inference_workers=14,adaptation_workers=4,optimize_standalone=True)
    original=Path(c['graph_cache_dir'])
    c.update(graph_cache_dir=str(cache))
    return c,original,src/'prompt.md'

def prepared(run,folder):
    from workflow.graph_target_cache import TargetCache
    from workflow.graph_replay import tree_sha256
    from agent.graph_val_cli import load_config
    from benchmarks.profiles import PROFILES
    cache=folder/'cache'
    c,original,prompt=make_config(run,cache)
    inputs.verify(run,'val',c)
    link_cache(original,cache)
    save(folder/'config.json',c)
    cfg=load_config(folder/'config.json')
    spec=PROFILES[run.profile]
    dataset=cfg.train_raw.parents[1]
    need(digest(dataset/spec['dataset_manifest'])==spec['dataset_manifest_sha256'] and
         digest(cfg.evaluation_manifest)==spec['evaluation_manifest_sha256'] and
         all(digest(dataset/s/'keys.csv')==spec['keys_sha256'][s] for s in ('train','validation','test')),
         'registration checks failed')
    need(cfg.expected_initial_model_sha256==digest(cfg.model_bundle/'weights.pt'),'wrong model')
    target=TargetCache(cfg)
    features={}
    for s, raw in target.splits.items():
        need(tree_sha256(raw)==run.pins[s+'_raw_sha256'],'raw data changed')
        path,hit=target.features(raw,cfg.model_bundle,s)
        need(hit,'prepared embeddings do not match the release')
        features[s]=path
    return cfg,prompt,features

def parity(run,cfg,features,work):
    """Permit a new profile on the fast path only after its own two split checks."""
    from graph.profiles import graph_profile, GRAPH_PROFILES
    from graph.parallel_detection import _invoke, _sample_windows
    profile=graph_profile(run.profile)
    if profile.parallel:
        return 'registered'
    qa=JOB/'qa'/('parity-'+run.profile+'.json')
    source={'profile':run.profile,'cuda':gpu()[0],'features':{s:p.name for s,p in features.items()},
            'model':cfg.expected_initial_model_sha256,'code':digest(APP/'graph/parallel_detection.py'),
            'seed':cfg.seed,'batch':cfg.batch_size}
    if not qa.is_file():
        evidence={}
        for s,p in features.items():
            r=_invoke(raw_dir=getattr(cfg,s+'_raw'),model_bundle=cfg.model_bundle,
                      output_dir=work/('probe-'+s),device=cfg.device,seed=cfg.seed,batch_size=cfg.batch_size,
                      embedding_model_dir=cfg.embedding_model_dir,prepared_features=p,probe=True)
            evidence[s]={k:r[k] for k in ('status','probe','model_sha256','gpu_count','checked_cells',
               'sampling_workers','labels_used','alarm_differences','max_probability_delta','reference_seconds','inference_seconds')}
        save(qa,dict(source=source,splits=evidence))
    data=read(qa)
    need(data['source']==source,'unbound parity check')
    for s,p in features.items():
        r=data['splits'][s]
        n=read(p/'graph/graph_manifest.json')['observation_count']
        need(r['status']=='SUCCESS' and r['probe'] and r['labels_used'] is False
             and r['checked_cells']==sum(min(64,n-i) for i in _sample_windows(n)) and r['checked_cells']>0
             and r['model_sha256']==source['model'] and r['gpu_count']==1 and r['sampling_workers']==14
             and r['alarm_differences']==0 and r['max_probability_delta']<=1e-5,'parallel parity check failed')
    # Per-process opt in. Leave the default whitelist in the original code untouched.
    GRAPH_PROFILES[run.profile]=dataclasses.replace(profile,parallel=True)
    return digest(qa)

def start(run):
    from agent.graph_val_runner import GraphValidationRunner
    from agent.terminal import run_with_terminal_signals
    from agent.runtime import make_model
    need(run.fresh and not os.path.lexists(run.exp) and not (run.meta/'val.start.json').exists(),'already started')
    need((OLD_RELEASE/'qa/exit.code').read_text().strip()=='0','prior validation did not close')
    need(Path.cwd()==APP and os.environ.get('CUDA_VISIBLE_DEVICES')==gpu()[0] and
         os.environ.get('DCA_PLAN_GUARD')=='1','invalid validation environment')
    integrity()
    rate=budgeting.learned()
    run.status('val','INPUT_CHECKS')
    with tempfile.TemporaryDirectory(dir=TEMP,prefix=run.key+'-') as wd:
        folder=Path(wd)
        cfg,prompt,features=prepared(run,folder)
        run.status('val','CHECK_PARALLEL')
        proof=parity(run,cfg,features,folder)
        probe=make_model()
        need(type(probe._plan_budget).__name__=='PlanBudget','model did not receive the quota guard')
        asyncio.run(probe.aclose())
        rows=budgeting.live()
        decision=budgeting.forecast(run,rows,rate)
        cap=capacity()
        if ((JOB/'HOLD').exists() or not decision['allow'] or cap['disk_gib']<95 or
                cap['ram_gib']<150 or gpu()[1]<18000):
            run.status('val','DEFERRED',quota=rows,forecast=decision,**cap)
            return 75
        integrity()
        run.exp.mkdir(mode=0o700)
        shutil.copyfile(folder/'config.json',run.exp/'config.json')
        shutil.copyfile(prompt,run.exp/'prompt.md')
        need(digest(run.exp/'prompt.md')==run.pins['prompt_sha256'],'prompt changed')
        config=digest(run.exp/'config.json')
        record=dict(run=run.key,at=now(),pid=os.getpid(),quota=rows,estimate=decision,
                    config=config,prompt=digest(run.exp/'prompt.md'),parity=proof,
                    immutable_features={k:v.name for k,v in features.items()},
                    release=digest(JOB/'app.sha256'),ops=digest(JOB/'ops.sha256'),**cap)
        save(run.meta/'val.start.json',record)
        save(run.exp/'start.json',record)
        run.status('val','RUNNING',pid=os.getpid(),**cap)
        result,signal=asyncio.run(run_with_terminal_signals(GraphValidationRunner(cfg).run((run.exp/'prompt.md').read_text())))
        need(not signal and result['status']=='SUCCESS_REPRODUCIBLE' and result['standalone_identical'] is True
             and result['standalone_check']=='PASS' and result['script_optimization']['status'] in ('ADOPTED','ORIGINAL'),
             'unverified or interrupted Val')
        need(digest(run.exp/'config.json')==config and read(run.host/'run_report.json')['code_sha256']==result['code_sha256'],
             'Val receipt mismatch')
        budgeting.snapshot(run)
        save(run.meta/'val.exit.json',dict(run=run.key,at=now(),exit=0,sha256=digest(run.host/'run_report.json'),config=config))
    run.status('val','DONE',rounds=result['rounds'],best=result['selected_code_round'],score=result['best_score'],
               optimization=result['script_optimization']['status'])
    return 0

if __name__=='__main__':
    os.umask(0o077)
    run=Run.parse(sys.argv[1])
    private(run.meta)
    with (JOB/'val.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            code=start(run)
        except BaseException as exc:
            run.status('val','STOPPED',error=type(exc).__name__)
            raise
        sys.exit(code)

