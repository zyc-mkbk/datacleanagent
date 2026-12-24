"""Compile both candidates in a disposable checkout. Never contact a model or use clinical data."""
from pathlib import Path
import hashlib
import os
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent

def main(root):
    root = Path(root).expanduser().resolve(strict=True)
    sys.path.insert(0, str(HERE / "ops"))
    from install import apply

    allowed = [
        "lib/__init__.py", "lib/agent_runtime.py", "config_loader.py", "model_config.yaml",
        "agent/__init__.py", "agent/harness_sandbox.py",
        "workflow/__init__.py", "workflow/reference_evaluation.py", "workflow/harness_evaluation.py",
    ]
    with TemporaryDirectory(prefix="dca-qa-") as tmp:
        scratch = Path(tmp).resolve()
        for name in allowed:
            file = root / name
            if not file.is_file() or file.resolve() != file:
                raise ValueError("Check project root or release identity")
            path = scratch / name
            path.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(file, path)
        apply(scratch)
        trial = scratch / "trial"
        shutil.copytree(scratch / "workflow", trial / "workflow")
        (trial / "__init__.py").touch()
        diff = HERE / "scorer_bench/reference_evaluation.patch"
        if hashlib.sha256((scratch / "workflow/reference_evaluation.py").read_bytes()).hexdigest() != (
            "61d1a6f7030d4a1c980d097bca64d27220c444228593452a7cc82333969d8ff7"
        ):
            raise RuntimeError("Reference scorer changed, re-audit the comparison")
        subprocess.run(["git", "apply", "--check", str(diff)], cwd=trial, check=True)
        subprocess.run(["git", "apply", str(diff)], cwd=trial, check=True)
        shutil.copytree(HERE / "tests", scratch / "tests")
        shutil.copyfile(HERE / "scorer_bench/test_parity.py", scratch / "tests/test_parity.py")
        env = dict(PATH=os.environ["PATH"], HOME=str(scratch), TMPDIR=str(scratch), LANG="en_US.UTF-8",
                   PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1", DCA_SKIP_LOCAL_MODEL_CONFIG="1",
                   PYTHONPATH=os.pathsep.join([str(scratch), str(HERE / "ops")]),
                   CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
        subprocess.run([sys.executable, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests"],
                       cwd=scratch, env=env, check=True)

if __name__ == "__main__":
    os.umask(0o077)
    main(sys.argv[1] if len(sys.argv)>1 else HERE.parents[1])

