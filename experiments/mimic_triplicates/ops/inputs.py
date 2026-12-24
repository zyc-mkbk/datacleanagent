"""Check frozen contract and all host inputs once before launching and again at handoff."""
from pathlib import Path
import sys
from layout import (BASE, APP, ASSETS, JOB, ROOT, PROFILES, Run, need, read, digest,
                    save, now, oldpair)

def files(path, n):
    items=sorted(path.rglob('*.csv'))
    need(len(items)==n and all(p.resolve()==p and p.is_file() for p in items),'unexpected table set')
    return items

def index(key,c,split):
    from graph.profiles import graph_profile
    profile=graph_profile(key)
    dirty=Path(c['train_raw']).parents[1]
    clean=Path(c['validation_clean_split']).parent
    need(dirty.parent==ASSETS/'dirty' and clean.parent==ASSETS/'clean','asset directory mismatch')
    need(all(Path(c[name])==dirty/sub for name,sub in (
        ('train_raw','train/raw'),('train_reference','train/reference'),
        ('validation_raw','validation/raw'),('validation_gold','validation/reference'))),'mixing cohorts')
    need(Path(c['validation_clean_split'])==clean/'val','wrong clean split')
    if split=='test':
        p=dirty/'test'
        q=clean/'test'
        n=29 if key.startswith('icu5000-') else profile.raw_tables
        fs=files(p/'raw',n)+files(p/'reference',profile.targets)+files(q/'raw',n)
    else:
        p=dirty/'validation'
        q=clean/'val'
        n=profile.raw_tables
        fs=files(p/'raw',n)+files(p/'reference',profile.targets)+files(q/'raw',n)
        fs+=files(dirty/'train/raw',n)+files(dirty/'train/reference',profile.targets)
    fs += [p/'keys.csv',q/'keys.csv',p/'mimic_native_error_log.csv']
    return {str(f.relative_to(ASSETS)):digest(f) for f in fs}

def verify(run,split,c):
    p=run.pins
    need(p['profile']==run.profile and c['benchmark_profile']==run.profile,'case mismatch')
    need(digest(Path(c['evaluation_manifest']))==p['evaluation_sha256'],'schema changed')
    need(index(run.profile,c,split)==p[split], 'split digest mismatch')

def contract(key):
    exp,te=oldpair(key)
    host=exp/'val/host'
    m=read(host/'run_manifest.json')
    old=read(te/'test/host/run_manifest.json')
    result=read(te/'test/host/run_report.json')
    cfg=read(exp/'config.json')
    need(cfg['benchmark_profile']==key and cfg['experiment_dir']==str(exp/'val'),'unrelated source')
    need(result['status']=='SUCCESS' and result['scored'] and result['test_execution_count']==1,'wrong reference run')
    need(old['frozen_snapshot_sha256']==result['frozen_snapshot_sha256'],'test snapshot mismatch')
    need(Path(old['test_raw'])==Path(cfg['train_raw']).parents[1]/'test/raw','different raw dataset')
    eva=APP/'evaluation_manifests'/Path(cfg['evaluation_manifest']).name
    need(digest(eva)==m['evaluation_manifest_sha256']==old['evaluation_manifest_sha256'],'manifest mismatch')
    need(digest(exp/'prompt.md')==m['prompt_sha256'],'wrong task prompt')
    need(all(Path(cfg[k]).is_dir() for k in ('graph_cache_dir','source_graph_dir','embedding_model_dir','model_bundle','source_supervision_dir','source_embedding_dir')),'graph dependencies missing')
    need(digest(Path(cfg['model_bundle'])/'weights.pt')==cfg['expected_initial_model_sha256']==m['initial_model_sha256'],'wrong detector')
    need([cfg[k] for k in ('seed','batch_size','epochs','learning_rate','max_rounds','patience','adaptation_enabled')]==[666,64,2,3e-5,20,3,True],'protocol changed')
    return dict(profile=key,source=str(exp),source_test=str(te/'test'),config_sha256=digest(exp/'config.json'),
                prompt_sha256=m['prompt_sha256'], train_raw_sha256=m['train_raw_sha256'],
                validation_raw_sha256=m['validation_raw_sha256'], evaluation_sha256=digest(eva),
                source_skills=m.get('skills'),initial_model_sha256=m['initial_model_sha256'])

def collect(key):
    case=contract(key)
    exp,te=oldpair(key)
    cfg=read(exp/'config.json')
    case['val']=index(key,cfg,'val')
    case['test']=index(key,cfg,'test')
    m=read(exp/'val/host/test_reservation.json')
    sid=m.get('test_inputs_sha256')
    if sid:
        match=[f for f in (BASE/'setup').glob('*/stage/inputs.json') if digest(f)==sid]
        need(len(match)==1,'missing original Test input manifest')
        original=read(match[0])
        need(original['profile']==key and {a['path']:a['sha256'] for a in original['files']}==case['test'],'changed original assets')
    else:
        need(key.startswith('k29-'),'unrecognized source without asset index')
    metrics=te/'test/host/error_metrics/final.json'
    if key=='k29-1p6':
        metrics=ROOT/'legacy/k29-1p6-exp07-final.json'
    prior=read(metrics)
    need(prior['native_log_sha256']==next(v for k,v in case['test'].items() if k.endswith('/mimic_native_error_log.csv')),'different native ledger')
    case['prior_test_index']=sid
    dest=JOB/'inputs'/f'{key}.json'
    if dest.exists():
        need(read(dest)==case,'pin changed')
    else:
        save(dest,case)
    print(now(),key,len(case['val']),len(case['test']),'OK',flush=True)

if __name__=='__main__':
    selected=sys.argv[1:] or list(PROFILES)
    for key in selected:
        need(key in PROFILES,'unregistered profile')
        print(now(),key,'checking',flush=True)
        collect(key)

