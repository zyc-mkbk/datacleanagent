"""One-off, fixed scope. Compress historical runs and retire only verified copies of large round CSVs."""
import argparse
import fcntl
import os
import re
import stat
import time
from pathlib import Path

import archive as ar
from layout import (ROOT, JOB, LOG, GIB, ALL, ENTERED, Run, private, now, digest, read, save, need, syncdir,
                    capacity, integrity)
import report

# Audited scope at 2026-12-23 13:25 CST. r2 already has a verified whole-run archive.
EXPECTED={'n18-4p7.r2':457,'i48-1p6.r1':195,'i48-4p7.r1':226,'n18-4p7.r1':281,
          'icu5000-4p7.r1':203,'icu5000-1p6.r1':203,'n18-1p6.r1':221,'k29-4p7.r1':147,'k29-1p6.r1':119}
MINIMUM=1<<20
ROOTS=('train','validation')
CSV_NAMES={'chartevents.csv','labevents.csv','poe.csv','pharmacy.csv','emar.csv','emar_detail.csv'}
PACKS=ROOT/'archives'
HISTORY=ROOT/'historical-retention'
RANGE_DIR=Path('val/host/rounds')


def allowed(name):
    ar.safe(name)
    parts=Path(name).parts
    if len(parts)<6 or parts[:4]!=('run','val','host','rounds') or not re.fullmatch('round_[0-9]{4}',parts[4]):
        return False
    suffix=parts[5:]
    if len(suffix)==1:
        return suffix[0] in {'train_alarm_changes.csv','validation_alarm_changes.csv'}
    if suffix[0] in ('candidate','fallback'):
        suffix=suffix[1:]
    if len(suffix)<2:
        return False
    stage,sub=suffix[0],suffix[1:]
    if stage in ('detection','train_detection'):
        return sub==('predictions.csv',)
    if stage=='evidence' and sub==('pseudo_cells.csv',):
        return True
    if stage in ROOTS and sub in (('agent_reviews.csv',),('review','combined_predictions.csv'),('repair_runtime','tmp','reviews.csv')):
        return True
    return (stage in ROOTS+('evidence',) and len(sub)==3 and
            sub[:2] in (('repaired','icu'),('repaired','hosp'),('result','icu')) and sub[-1] in CSV_NAMES)


def extras(r):
    # Capture the original test attempt and the final verified recovery path if they differ.
    files={'records/result.json':r.meta/'result.json','contract/'+r.profile+'.json':JOB/'inputs'/(r.profile+'.json')}
    if not r.test.is_relative_to(r.exp):
        need(r.key in ('n18-1p6.r1','icu5000-4p7.r1'),'unexpected additional test path')
        files['recovered']=r.test.parent
    if r.key=='k29-1p6.r1':
        for f in ('k29-1p6-exp07-final.json','k29-1p6-exp07-val-round2-final.json'):
            files['recomputed/'+f]=ROOT/'legacy'/f
    return files


def candidates(content,source):
    todo=[]
    for name,(p,s) in sorted(content.items()):
        if (not stat.S_ISREG(s[-1]) or s[2]<MINIMUM or p.suffix!='.csv'
              or not p.is_relative_to(source/RANGE_DIR)):
            continue
        need(allowed(name) and source.joinpath(*Path(name).parts[1:])==p,'unreviewed CSV')
        need(ar.ordinary(p).st_nlink==1,'shared data file')
        todo.append(name)
    return todo


def check_set(content,checks,source,missing=frozenset()):
    allrun={n for n in checks if n=='run' or n.startswith('run/')}
    need(allrun-missing=={k for k in content if k=='run' or k.startswith('run/')},'original content set changed')
    for n,(p,s) in content.items():
        a=checks[n]
        if stat.S_ISREG(s[-1]):
            need(a['kind']=='file' and s[2]==a['size'] and digest(p)==a['sha256'],'file changed')
        else:
            need(a['kind']=='dir','directory changed')


def verify_targets(root,content,entries,targets):
    result={}
    for n in targets:
        p,s=content[n]
        a=entries[n]
        need(allowed(n) and p==root.joinpath(*Path(n).parts[1:]) and p.is_relative_to(root/RANGE_DIR),'out of scope')
        st=ar.ordinary(p)
        need(stat.S_ISREG(st.st_mode) and st.st_nlink==1 and st.st_size==s[2]==a['size']>=MINIMUM
             and (st.st_dev,st.st_ino,st.st_mtime_ns,st.st_ctime_ns)==(s[0],s[1],s[3],s[5]),'input changed')
        need(a['kind']=='file' and digest(p)==a['sha256'],'unverified content')
        result[n]=dict(sha256=a['sha256'],size=a['size'],blocks=st.st_blocks)
    return result


def retire(root,content,entries,items):
    # Inode, mtime, link count and contents are rechecked immediately before each unlink.
    need(items,'empty selection')
    verified=verify_targets(root,content,entries,list(items))
    need(verified==items,'selection drift')
    for n,info in items.items():
        p,_=content[n]
        need(verify_targets(root,content,entries,[n])[n]==info,'input changed after verification')
        p.unlink()
        syncdir(p.parent)


def reconcile(r):
    stored=read(r.meta/'result.json')
    need(stored['key']==r.key and stored==report.capture(r),'scored result identity changed')
    return digest(r.meta/'result.json')


def handle(r,preview):
    need(r.key in EXPECTED and not r.fresh and (r.rep==1 or r.key==ENTERED),'scope')
    need(r.exp.is_dir() and r.exp.resolve()==r.exp,'bad original directory')
    key=r.key
    fresh_pack=r.rep==1
    folder=HISTORY/key
    record=folder/'receipt.json'
    idx=PACKS/(key+'.manifest.json')
    path=PACKS/(key+'.tar.gz')
    if record.exists():
        prior=read(record)
        need(prior['key']==key and digest(path)==prior['archive_sha256'] and digest(idx)==prior['manifest_sha256'],'receipt invalid')
        print(now(),key,'already verified',flush=True)
        return
    need(not (folder/'plan.json').exists(),'inspect any interrupted reduction manually')
    signature=reconcile(r)
    additional=extras(r) if fresh_pack else {}
    initial=ar.inventory(r.exp,additional)
    targets=candidates(initial,r.exp)
    need(len(targets)==EXPECTED[key],'source count drift')
    print(now(),key,'eligible',len(targets),round(sum(initial[k][1][2] for k in targets)/GIB,3),flush=True)
    if preview:return
    private(folder)
    if not idx.exists() and not path.exists():
        need(fresh_pack,'expected existing original archive')
        receipt,packed=ar.publish(PACKS,key,r.exp,additional)
        need(initial==packed,'source changed')
        manifest=read(idx)
    else:
        need(idx.is_file() and path.is_file() and idx.resolve()==idx and path.resolve()==path,'partial archive publication')
        manifest=read(idx)
        receipt={k:v for k,v in manifest.items() if k!='entries'}
        if not fresh_pack:
            need(read(r.meta/'archive.json')==receipt,'unexpected N18 package')
            check=read(JOB/'qa'/('confirmed-restore-'+key+'.json'))
            need(check.get('full_restore') and check['archive_sha256']==receipt['sha256'],'restore validation not found')
        need(digest(path)==receipt['sha256'],'existing archive changed')
        ar.verify(path,manifest['entries'])
    checks=manifest['entries']
    need(all(manifest[k]==v for k,v in receipt.items()) and receipt['key']==key and receipt['name']==path.name
         and path.stat().st_size==receipt['compressed_bytes'] and receipt['files']==sum(x['kind']=='file' for x in checks.values()),
         'unexpected archive metadata')
    if fresh_pack:
        need(set(initial)==set(checks),'missing companion files')
    check_set(initial,checks,r.exp)
    items=verify_targets(r.exp,initial,checks,targets)
    index_hash=digest(idx)
    need(verify_final(idx,index_hash,path,receipt,initial,r.exp,additional),'archive or originals changed')
    need(signature==reconcile(r),'source result changed before release')
    save(folder/'plan.json',dict(key=key,at=now(),archive_sha256=receipt['sha256'],manifest_sha256=index_hash,files=items))
    print(now(),key,'whole archive and CSV verified',flush=True)
    retire(r.exp,initial,checks,items)
    retained=ar.inventory(r.exp,additional)
    need(set(retained)==set(initial)-set(items),'non-target missing after compaction')
    check_set(retained,checks,r.exp,set(items))
    need(signature==reconcile(r) and digest(idx)==index_hash and digest(path)==receipt['sha256'],'post-verification failed')
    original=sum(t['size'] for t in items.values())
    allocated=sum(t['blocks'] for t in items.values())*512
    cost=(path.stat().st_blocks+idx.stat().st_blocks)*512 if fresh_pack else 0
    summary=dict(key=key,at=now(),archive_sha256=receipt['sha256'],manifest_sha256=index_hash,original_bytes=receipt['original_bytes'],
             files=receipt['files'],archive_bytes=receipt['compressed_bytes'],already_packed=not fresh_pack,
             retired_csv_count=len(items),retired_bytes=original,estimated_net_bytes=allocated-cost,
             result_sha256=signature,verified=True,space_after_gib=capacity()['disk_gib'])
    save(record,summary)
    print(now(),key,'verified after release',len(items),round((allocated-cost)/GIB,3),summary['space_after_gib'],flush=True)


def verify_final(idx,index_hash,path,receipt,initial,root,additional):
    return digest(idx)==index_hash and digest(path)==receipt['sha256'] and initial==ar.inventory(root,additional)


if __name__=='__main__':
    os.umask(0o077)
    a=argparse.ArgumentParser()
    a.add_argument('mode',choices=['preview','archive-and-release'])
    a.add_argument('keys',nargs='+',choices=list(EXPECTED))
    args=a.parse_args()
    need(len(args.keys)==len(set(args.keys)),'duplicate selection')
    integrity()
    if args.mode=='preview':
        for k in args.keys:handle(Run.parse(k),True)
    else:
        private(HISTORY)
        with (HISTORY/'exclusive.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            for k in args.keys:handle(Run.parse(k),False)
