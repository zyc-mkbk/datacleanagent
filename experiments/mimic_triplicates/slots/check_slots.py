from prepare_slots import build,HERE,ROOT,CODE
from pathlib import Path
import sys
import tempfile
import os
import shutil
import subprocess

if __name__=='__main__':
    os.umask(0o077)
    with tempfile.TemporaryDirectory() as tmp:
        d=Path(tmp).resolve()/'trial'
        build(d)
        project=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else ROOT.parents[1]
        app=d/'app'
        for name in ('lib/__init__.py','lib/agent_runtime.py','agent/__init__.py','agent/harness_sandbox.py',
                     'config_loader.py','model_config.yaml'):
            path=project/name
            if path.resolve(strict=True)!=path:
                raise ValueError('expected a regular source file')
            (app/name).parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(path,app/name)
        sys.path.insert(0,str(d/CODE))
        from install import apply
        apply(app)
        env=dict(PATH=os.environ['PATH'],HOME=tmp,TMPDIR=tmp,LANG='en_US.UTF-8',
                 PYTHONNOUSERSITE='1',PYTHONDONTWRITEBYTECODE='1',PYTHONPATH=os.pathsep.join((str(d/CODE),str(app))),
                 DCA_SKIP_LOCAL_MODEL_CONFIG='1',CUDA_VISIBLE_DEVICES='')
        subprocess.run([sys.executable,'-B','-m','pytest','-p','no:cacheprovider','-q',
                        str(HERE/'test_slots.py'),str(ROOT/'tests'),str(ROOT/'admission/test_window.py')],
                        cwd=d,env=env,check=True)
