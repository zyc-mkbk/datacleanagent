"""Run this candidate entirely in a disposable copy of the host. No data or keys."""
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
SHA256 = {
    'workflow/graph_pseudo.py': 'd7f670a5389b502f6f817759197799f171ec99d5dd3dca0bbf20d4374bcf04e8',
    'agent/graph_val_runner.py': '3734826f99de572b2e2677b8e2483ab2dfa8aced60d5c2ac530f42aa7cdbbd5d',
}

def check(root):
    root = root.expanduser().resolve(strict=True)
    with tempfile.TemporaryDirectory(prefix='dca-review-') as temp:
        scratch = Path(temp).resolve()
        for file, sha in SHA256.items():
            if hashlib.sha256((root / file).read_bytes()).hexdigest() != sha:
                raise RuntimeError('Different source version, re-audit the candidate')
        for folder in ['agent', 'benchmarks', 'graph', 'lib', 'workflow', 'scoring']:
            for src in sorted((root / folder).rglob('*.py')):
                if not src.is_file() or src.resolve() != src:
                    raise ValueError('Unsafe source')
                dest = scratch / src.relative_to(root)
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, dest)
        for name in ['config_loader.py', 'model_config.yaml']:
            if (root / name).is_file():
                shutil.copyfile(root / name, scratch / name)
        shutil.copyfile(scratch / 'workflow/graph_pseudo.py', scratch / 'original_pseudo.py')
        shutil.copyfile(HERE / 'checks.py', scratch / 'checks.py')
        env = dict(PATH=os.environ['PATH'], HOME=str(scratch), TMPDIR=str(scratch), LANG='en_US.UTF-8',
                   PYTHONNOUSERSITE='1', PYTHONDONTWRITEBYTECODE='1', DCA_SKIP_LOCAL_MODEL_CONFIG='1',
                   PYTHONPATH=str(scratch), CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
        for cmd in [['git', 'apply', '--check', str(HERE / 'train_review.patch')],
                    ['git', 'apply', str(HERE / 'train_review.patch')],
                    [sys.executable, '-B', '-m', 'pytest', '-q', '-p', 'no:cacheprovider', 'checks.py']]:
            subprocess.run(cmd, cwd=scratch, check=True, env=env)

if __name__ == '__main__':
    os.umask(0o077)
    check(Path(sys.argv[1]) if len(sys.argv)>1 else HERE.parents[2])
