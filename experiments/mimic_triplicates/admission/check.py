"""Offline tests for a disposable copy of the alternate admission controller."""
from pathlib import Path
import os
import tempfile
import subprocess
import sys
from prepare import revise, CODE

if __name__ == '__main__':
    os.umask(0o077)
    home = Path(__file__).resolve().parent
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp).resolve()/'trial'
        revise(folder)
        env = dict(PATH=os.environ['PATH'], HOME=tmp, TMPDIR=tmp, LANG='en_US.UTF-8',
                   PYTHONNOUSERSITE='1', PYTHONDONTWRITEBYTECODE='1', PYTHONPATH=str(folder/CODE),
                   DCA_SKIP_LOCAL_MODEL_CONFIG='1', CUDA_VISIBLE_DEVICES='')
        subprocess.run([sys.executable, '-B', '-m', 'pytest', '-q', '-p', 'no:cacheprovider',
                        str(home/'test_window.py')],env=env,cwd=folder,check=True)
