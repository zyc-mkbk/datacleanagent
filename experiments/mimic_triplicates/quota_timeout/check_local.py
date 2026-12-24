"""Generate an isolated library, apply the batch installer and run offline regressions."""
import os,sys,tempfile,shutil,subprocess,hashlib
from pathlib import Path
D=Path(__file__).resolve().parent
ROOT=D.parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def check(project):
    os.umask(0o077)
    with tempfile.TemporaryDirectory() as tmp:
        stage=Path(tmp).resolve()/'qa'
        stage.mkdir()
        app=stage/'app'
        for name in ('lib/__init__.py','lib/agent_runtime.py','agent/__init__.py','agent/harness_sandbox.py','config_loader.py','model_config.yaml'):
            p=project/name
            if p.resolve(strict=True)!=p:raise RuntimeError('unsafe import')
            (app/name).parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(p,app/name)
        ops=stage/'ops'
        from assemble import build
        ops=build(stage/'deploy')
        shutil.copyfile(D/'plan_budget.py',ops/'plan_budget.py')
        sys.path.insert(0,str(ops))
        from install import apply
        apply(app)
        assert sha(app/'lib/plan_budget.py')=='934fb7dd48cfc73a5c7a0754158cde18d8d69b2234c22cfe16f365f3f51757c8'
        env=dict(PATH=os.environ['PATH'],HOME=tmp,TMPDIR=tmp,LANG='en_US.UTF-8',PYTHONNOUSERSITE='1',
                 PYTHONDONTWRITEBYTECODE='1',PYTHONPATH=os.pathsep.join((str(ops),str(app))),
                 DCA_SKIP_LOCAL_MODEL_CONFIG='1',CUDA_VISIBLE_DEVICES='',PREVIOUS_GUARD=str(ROOT/'ops/plan_budget.py'))
        subprocess.run([sys.executable,'-B','-m','pytest','-p','no:cacheprovider','-q','--tb=short',
                        str(ROOT/'slots/test_slots.py'),str(ROOT/'tests'),str(ROOT/'admission/test_window.py'),
                        str(D/'test_recovery_guard.py'),str(D/'test_timeout.py'),str(D/'test_rotation.py')],cwd=stage,env=env,check=True)
if __name__=='__main__':check(Path(sys.argv[1]).resolve())
