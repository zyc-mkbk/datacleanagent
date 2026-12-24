"""One private, lossless archive per completed run. Verify before replacing ANY new data."""
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import stat
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory
from uuid import uuid4

from layout import (Run, ROOT, APP, JOB, BASE, LOG, ENTERED, GIB, read, save, digest, need,
                    private, now, syncdir, integrity, optional)
from report import ensure, capture

def ordinary(p):
    s=p.lstat()
    need(p.resolve()==p and (stat.S_ISREG(s.st_mode) or stat.S_ISDIR(s.st_mode))
         and s.st_uid==os.getuid(),'unsafe archive input')
    need(p.name not in ('model_config.local.yaml','.env','id_rsa','id_ed25519'),'config in deliverables')
    return s

def safe(name):
    p=PurePosixPath(name)
    need(not p.is_absolute() and '..' not in p.parts and str(p)==name and name not in ('','.'),
         'invalid relative archive path')
    return name

def inventory(root,extras):
    content={}
    def add(p,name):
        s=ordinary(p)
        need(safe(name) not in content,'duplicate archive member')
        content[name]=(p,(s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,stat.S_IMODE(s.st_mode),s.st_ctime_ns,s.st_mode))
        if stat.S_ISDIR(s.st_mode):
            for sub in sorted(p.iterdir()):
                add(sub,name+'/'+sub.name)
    add(root,'run')
    for name,f in sorted(extras.items()):
        add(f,name)
    return content

def write_archive(file,content):
    checks={}
    cmd=['/usr/bin/pigz','-n','-2','-p','3','-c'] if Path('/usr/bin/pigz').exists() else ['gzip','-n','-2','-c']
    with file.open('xb') as dest:
        with subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=dest) as compressor:
            try:
                with tarfile.open(fileobj=compressor.stdin,mode='w|',format=tarfile.PAX_FORMAT,bufsize=2**20) as bundle:
                    for name,(p,s) in sorted(content.items()):
                        info=tarfile.TarInfo(name)
                        info.mode=s[4]&0o700
                        info.mtime=s[3]//10**9
                        if stat.S_ISDIR(s[-1]):
                            info.type=tarfile.DIRTYPE
                            bundle.addfile(info)
                            checks[name]={'kind':'dir'}
                        else:
                            info.size=s[2]
                            need(ordinary(p).st_ino==s[1],'file changed before packing')
                            with p.open('rb') as src:
                                value=hashlib.file_digest(src,'sha256').hexdigest()
                                src.seek(0)
                                bundle.addfile(info,src)
                            checks[name]={'kind':'file','size':s[2],'sha256':value}
            finally:
                compressor.stdin.close()
            need(compressor.wait()==0,'compression failed')
        dest.flush()
        os.fsync(dest.fileno())
    return checks

def verify(file,checks):
    seen=set()
    with gzip.open(file,'rb') as f:
        with tarfile.open(fileobj=f,mode='r|',bufsize=2**20) as tar:
            for member in tar:
                name=safe(member.name)
                need(name in checks and name not in seen,'unexpected or repeated entry')
                item=checks[name]
                seen.add(name)
                if member.isdir():
                    need(item['kind']=='dir','folder changed')
                else:
                    need(member.isreg() and not member.issparse() and item['kind']=='file'
                         and member.size==item['size'],'unsafe member type or size')
                    data=hashlib.sha256()
                    with tar.extractfile(member) as stream:
                        while chunk:=stream.read(2**20):
                            data.update(chunk)
                    need(data.hexdigest()==item['sha256'],'archive checksum mismatch')
        while f.read(2**20):
            pass  # consume the entire gzip trailer and verify CRC
    need(seen==set(checks),'missing members')

def publish(folder,key,source,extras):
    private(folder)
    dest=folder/(key+'.tar.gz')
    index=folder/(key+'.manifest.json')
    need(not os.path.lexists(dest) and not os.path.lexists(index),'archive already exists')
    content=inventory(source,extras)
    total=sum(s[2] for _,s in content.values() if stat.S_ISREG(s[-1]))
    need(shutil.disk_usage(folder).free>=total+32*GIB,'insufficient space for verified copy')
    with TemporaryDirectory(dir=folder,prefix='.packing-') as work:
        tmp=Path(work)/'run.tar.gz'
        checks=write_archive(tmp,content)
        verify(tmp,checks)
        need(content==inventory(source,extras),'source changed during verification')
        receipt=dict(key=key,name=dest.name,sha256=digest(tmp),files=sum(i['kind']=='file' for i in checks.values()),
                     original_bytes=total,compressed_bytes=tmp.stat().st_size,verified=now())
        os.link(tmp,dest)
        syncdir(folder)
        save(index,dict(**receipt,entries=checks))
        need(read(index)['entries']==checks and digest(dest)==receipt['sha256'],'publication changed')
    return receipt,content

def companions(run):
    files={}
    for name in ('result.json','val.start.json','val.exit.json','val.process.json','val.usage.json','val.quota.json',
                 'val.cost.json','test.process.json','test.success.json','test.json','launch.json'):
        p=run.meta/name
        if p.is_file():
            files['records/'+p.name]=p
    for phase in ('val','test'):
        p=LOG/(run.key+'.'+phase+'.log')
        if p.is_file():
            files['logs/'+p.name]=p
    for p in (JOB/'inputs'/(run.profile+'.json'), JOB/'app.sha256',JOB/'ops.sha256',JOB/'pins.sha256'):
        files['contract/'+p.name]=p
    if run.key==ENTERED:
        for name in ('offline-app.sha256','offline-ops.sha256','offline-pins.sha256'):
            files['contract/'+name]=JOB/name
    return files

def compact(run,content,extras,receipt):
    # The already-running N18 experiment and every historical experiment stay intact.
    need(run.fresh and run.exp==ROOT/'work'/run.key and run.exp.resolve()==run.exp,'refusing legacy or unknown path')
    need(receipt['key']==run.key and (run.meta/'test.success.json').is_file(),'missing verified Test')
    dest=ROOT/'archives'/receipt['name']
    index=ROOT/'archives'/(run.key+'.manifest.json')
    need(dest.name==run.key+'.tar.gz' and digest(dest)==receipt['sha256']==read(index)['sha256'],'wrong archive')
    need(content==inventory(run.exp,extras),'sources changed after verification')
    # Keep the reservation, score, configuration and log index outside the archive.
    # Delete only the renamed, verified copy, never a user-selected arbitrary path.
    tomb=run.exp.with_name('.sealed-'+run.key+'-'+uuid4().hex)
    need(not tomb.exists(),'conflicting temporary name')
    run.exp.rename(tomb)
    syncdir(tomb.parent)
    run.exp.mkdir(mode=0o700)
    summary=read(run.meta/'result.json')
    save(run.exp/'ARCHIVED.json',receipt)
    save(run.exp/'result.json',summary)
    for item in ('config.json','prompt.md','val/host/test_reservation.json','val/host/run_report.json',
                 'test/host/run_report.json','test/host/test_started.json','test/host/error_metrics/final.json'):
        target=run.exp/item
        target.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
        shutil.copyfile(tomb/item,target)
        need(digest(target)==read(index)['entries']['run/'+item]['sha256'],'summary copy mismatch')
    save(run.meta/'archive.json',receipt)
    need(tomb.parent==ROOT/'work' and tomb.resolve()==tomb and tomb.name.startswith('.sealed-'+run.key+'-')
         and tomb.stat().st_ino==content['run'][1][1] and dest.is_file() and index.is_file(),
         'unexpected replacement path')
    shutil.rmtree(tomb)
    syncdir(tomb.parent)

def archive(run):
    need(run.rep>1 and not (run.meta/'archive.json').exists(),'old or already archived')
    if run.key==ENTERED:
        need((LOG/(run.key+'.test.exit')).read_text().strip()=='0','Test not closed')
    else:
        need(all(read(run.meta/(s+'.process.json'))['exit']==0 for s in ('val','test')),'active experiment')
    need((run.meta/'test.success.json').is_file() and ensure(run)==capture(run),'unverified result')
    run.status('pack','VERIFY_AND_COMPRESS')
    extras=companions(run)
    record,content=publish(ROOT/'archives',run.key,run.exp,extras)
    if run.fresh:
        compact(run,content,extras,record)
    else:
        save(run.meta/'archive.json',record)
    run.status('pack','DONE',files=record['files'],bytes=record['compressed_bytes'],original_retained=not run.fresh)

if __name__=='__main__':
    os.umask(0o077)
    job=Run.parse(sys.argv[1])
    with (JOB/'pack.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        integrity()
        os.nice(10)
        archive(job)

