"""Private finite replication batch. No scheduler hooks, secrets or clinical records."""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone, timedelta
from pathlib import Path
from uuid import uuid4

OPS = Path(__file__).resolve().parent
JOB = OPS.parent
BASE = JOB.parents[1]
APP = JOB / ("offline" if os.environ.get("DCA_LEGACY_ONLY")=="1" else "app")
RUNS = BASE / "runs"
ROOT = RUNS / JOB.name
LOG = JOB / "logs"
TEMP = JOB / "tmp"
QUOTA = JOB / "quota"
PRIV = BASE / 'app/model_config.local.yaml'
ASSETS = BASE / "assets"
CST = timezone(timedelta(hours=8))
ENTERED = "n18-4p7.r2"
OLD_RELEASE = BASE / "releases/n18-final-4p7-exp02"
PROFILES = ('i48-1p6','i48-4p7','n18-1p6','k29-1p6','icu5000-1p6',
            'icu5000-4p7','k29-4p7','n18-4p7')
GIB = 1 << 30

def now():
    return datetime.now(CST).isoformat(timespec='seconds')

def need(ok, reason):
    if not ok:
        raise RuntimeError(reason)

def read(path):
    return json.loads(Path(path).read_bytes())

def optional(path):
    try:
        return read(path)
    except FileNotFoundError:
        return {}

def save(path, obj, *, replace=False):
    path = Path(path)
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    temp = path.with_name(f'.{path.name}.{uuid4().hex}.tmp')
    try:
        with temp.open('xb') as f:
            f.write((json.dumps(obj, indent=2, allow_nan=False, ensure_ascii=False)+'\n').encode())
            f.flush()
            os.fsync(f.fileno())
        if replace:
            os.replace(temp, path)
        else:
            os.link(temp,path)
        syncdir(path.parent)
    finally:
        temp.unlink(missing_ok=True)

def syncdir(path):
    fd=os.open(path,os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)

def digest(path):
    p=Path(path)
    need(p.resolve(strict=True) == p.absolute() and p.is_file(), "not a plain pinned file")
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def shaobj(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def private(folder):
    folder.mkdir(exist_ok=True,parents=True,mode=0o700)
    st=folder.stat()
    need(folder.resolve()==folder and st.st_uid==os.getuid() and not st.st_mode & 0o077,'folder is not private')

def capacity():
    ram=int(Path('/proc/meminfo').read_text().split('MemAvailable:')[1].split()[0]) / 2**20
    return dict(disk_gib=round(shutil.disk_usage(ROOT).free/GIB,1),ram_gib=round(ram,1))

def gpu():
    out=subprocess.check_output(['/usr/bin/nvidia-smi','-i','7','--query-gpu=uuid,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True,timeout=15)
    name,free,util=map(str.strip,out.strip().split(','))
    need(name.startswith('GPU-'),'device not found')
    return name,int(free),int(util)

def environment(*, model=False, cuda=False):
    env=dict(HOME=str(Path.home()),USER=os.environ.get('USER',Path.home().name),
             LANG='C.UTF-8', TZ='Asia/Shanghai', TMPDIR=str(TEMP),
             PATH=str(Path(sys.executable).parent)+':/usr/local/bin:/usr/bin:/bin',
             PYTHONPATH=str(APP), PYTHONNOUSERSITE='1',PYTHONDONTWRITEBYTECODE='1',
             HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',OPENBLAS_NUM_THREADS='1',
             OMP_NUM_THREADS='2',CUDA_VISIBLE_DEVICES='', CUDA_DEVICE_ORDER='PCI_BUS_ID')
    if model:
        s=PRIV.stat()
        need(PRIV.resolve()==PRIV and s.st_uid==os.getuid() and not s.st_mode & 0o077,'private model settings required')
        env.update(DCA_MODEL_CONFIG=str(PRIV),DCA_PLAN_GUARD='1')
    else:
        env['DCA_SKIP_LOCAL_MODEL_CONFIG']='1'
    if cuda:
        env.update(CUDA_VISIBLE_DEVICES=gpu()[0],DCA_GRAPH_CUDA_DEVICE='7')
    return env

def integrity():
    for directory, file in [(APP,JOB/'app.sha256'),(OPS,JOB/'ops.sha256'),(JOB,JOB/'pins.sha256')]:
        subprocess.run(['/usr/bin/sha256sum','--quiet','-c',str(file)],cwd=directory,check=True,stdout=subprocess.DEVNULL)

def oldpair(key):
    need(key in PROFILES,'unknown profile')
    cohort,tier=key.split('-')
    dataset=f"{cohort}_mimicraw{'2' if cohort=='i48' else ''}_{tier}_rgcn"
    exp=RUNS/dataset/('exp07' if key=='k29-1p6' else 'exp01')
    test=RUNS/'postval-recovery-20261221/attempt2'/key if key in ('n18-1p6','icu5000-4p7') else exp
    return exp,test

@dataclass(frozen=True)
class Run:
    profile: str
    rep: int
    def __post_init__(self):
        need(self.profile in PROFILES and self.rep in (1,2,3),'unregistered repetition')
    @property
    def key(self):
        return f'{self.profile}.r{self.rep}'
    @property
    def exp(self):
        if self.rep==1:
            return oldpair(self.profile)[0]
        if self.key==ENTERED:
            return oldpair(self.profile)[0].parent/'exp02'
        return ROOT/'work'/self.key
    @property
    def test(self):
        return (oldpair(self.profile)[1] if self.rep==1 else self.exp)/'test'
    @property
    def host(self):
        return self.exp/'val/host'
    @property
    def meta(self):
        return ROOT/'records'/self.key
    @property
    def pins(self):
        return read(JOB/'inputs'/f'{self.profile}.json')
    @property
    def fresh(self):
        return self.rep>1 and self.key!=ENTERED
    @property
    def bundle(self):
        return self.exp/'script_replay'
    def status(self, phase, stage, **data):
        obj=dict(run=self.key,phase=phase,stage=stage,at=now(),**data)
        save(self.meta/(phase+'.json'),obj,replace=True)
        print(json.dumps(obj,ensure_ascii=False),flush=True)
    @classmethod
    def parse(cls,key):
        n,r=key.rsplit('.r',1)
        run=cls(n,int(r))
        need(run.key==key,'noncanonical key')
        return run

ALL = [Run(key,rep) for rep in (1,2,3) for key in PROFILES]
BATCH = [Run.parse(ENTERED)] + [r for r in ALL if r.fresh]

