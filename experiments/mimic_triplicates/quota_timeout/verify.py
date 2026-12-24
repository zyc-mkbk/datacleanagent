"""Rebuild the pinned queue in a private temporary folder, then test only on synthetic fixtures."""
from pathlib import Path
import hashlib,os,shutil,subprocess,sys,tempfile
D=Path(__file__).resolve().parent
def require(cond,what):
    if not cond:raise RuntimeError(what)
def digest(path):
    require(path.is_file() and path.resolve()==path,'regular file required')
    return hashlib.sha256(path.read_bytes()).hexdigest()
def check(project):
    src=project/'experiments/mimic_triplicates'
    for name,expected in [('ops/plan_budget.py','d299e0c206d4ef0f04c3f2b69842163f496b57ecc00dbc1ee6d9cd79d63c2102'),
        ('slots/ops_slots.sha256','d7c310a82125ac91333fc3cb25aed0761f8de1768f0a6c9d0dad5959822ac901'),
        ('slots/manager_slots.sha256','8863632a18cad92d3aa3774e1da91cc7b597677f52f246a2da099d67be31bb86')]:
        require(digest(src/name)==expected,'pinned version required')
    entries={}
    for line in (D/'SHA256SUMS').read_text().splitlines():
        h,name=line.split('  ',1)
        require(name not in entries and (D/name).resolve().is_relative_to(D) and digest(D/name)==h,'changed kit')
        entries[name]=h
    with tempfile.TemporaryDirectory(prefix='dataclean-quota-') as folder:
        root=Path(folder).resolve()
        guard=root/'quota_guard_fix'
        for name in entries:
            p=guard/name
            p.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(D/name,p)
        # No data, credentials, logs or network. The test setup imports from freshly reconstructed directories.
        require(digest(src/'SOURCE_SHA256SUMS')=='73be44b0cd8b18787dc8216dd1568a3e372842b475c2b10adb44e2243328d7e0','wrong base')
        shutil.copyfile(src/'SOURCE_SHA256SUMS',root/'SOURCE_SHA256SUMS')
        for name in ('ops','slots','admission','tests'):
            for f in (src/name).rglob('*'):
                if f.is_file() and f.suffix in ('.py','.sh','.sha256','.json','.patch') and not f.is_symlink():
                    dest=root/f.relative_to(src)
                    dest.parent.mkdir(parents=True,exist_ok=True)
                    shutil.copyfile(f,dest)
        env={'PATH':os.environ['PATH'],'LANG':'en_US.UTF-8','PYTHONDONTWRITEBYTECODE':'1','PYTHONNOUSERSITE':'1',
             'HOME':folder,'TMPDIR':folder,'DCA_SKIP_LOCAL_MODEL_CONFIG':'1','CUDA_VISIBLE_DEVICES':''}
        def run(*args):subprocess.run([sys.executable,'-B',*map(str,args)],env=env,cwd=root,check=True)
        run('slots/prepare_slots.py','slotstage1')
        run(guard/'create_guard.py')
        for name in ('plan_budget.py','rank.patch'):require(digest(guard/name)==entries[name],'different guard')
        run(guard/'assemble.py','compiled')
        for name in ('ops_guard.sha256','manager_guard.sha256'):require(digest(root/'compiled'/name)==entries[name],'control drift')
        run(guard/'check_local.py',project)
        print('Verified old and new manifests, quota ranking, rotation, offline gates and bounded early stop.')
if __name__=='__main__':
    os.umask(0o077)
    require(len(sys.argv)==2 and not sys.flags.optimize,'usage: python -B verify.py PROJECT_ROOT')
    check(Path(sys.argv[1]).resolve(strict=True))
