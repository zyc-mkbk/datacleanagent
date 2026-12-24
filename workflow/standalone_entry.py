"""Offline entrypoint. Execute the winner's own stage commands without detector inputs."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory


def hashes(root):
    result = {}
    for path in sorted(root.rglob("*.csv")):
        if path.is_symlink() or not path.is_file():
            raise ValueError("invalid output")
        with path.open("rb") as stream:
            result[path.relative_to(root).as_posix()] = hashlib.file_digest(stream, "sha256").hexdigest()
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    raw, out = args.raw.resolve(), args.output.resolve()
    root = Path(__file__).resolve().parent
    steps = root / "steps"
    commands = json.loads((root/"offline.json").read_bytes())
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    env.pop("GRAPH_REVIEW_PATH", None)
    # The same contract as execute_stage: the converter creates its own output.
    if os.path.lexists(args.output) or raw == out or raw in out.parents:
        raise ValueError("output must be a new directory outside the input")
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="script-only-") as scratch:
        temp = Path(scratch)
        reviews = temp / "reviews.csv"
        repaired = temp / "repaired"

        def stage(name, src, dst, extra):
            (temp / "phase").write_text(name)
            start = time.monotonic()
            cmd = ("import csv,runpy,sys; csv.field_size_limit(sys.maxsize); "
                   "sys.argv=sys.argv[1:]; runpy.run_path(sys.argv[0],run_name='__main__')")
            argv = [a.replace("{raw_root}", str(src)).replace("{output_dir}", str(dst))
                    .replace("{python}", sys.executable) for a in commands[name][1:]]
            subprocess.run([sys.executable, "-B", "-c", cmd, *argv], cwd=steps,
                           env={**env, **extra}, check=True)
            return round(time.monotonic()-start, 3)

        repair_s = stage("repair", raw, repaired, {"GRAPH_REVIEW_PATH": str(reviews)})
        repaired_hashes = hashes(repaired)
        if (set(repaired_hashes) != {p.relative_to(raw).as_posix() for p in raw.rglob("*.csv")}
                or not reviews.stat().st_size or reviews.is_symlink()):
            raise ValueError("incomplete repairs")
        convert_s = stage("convert", repaired, out, {})
        if not out.is_dir() or out.is_symlink():
            raise ValueError("invalid result directory")
        result = hashes(out)
        if sorted(result) != commands["tables"]:
            raise ValueError("incomplete targets")
        (temp/"phase").write_text("seal")
        with zipfile.ZipFile(out/"script_reviews.zip", "x", compression=zipfile.ZIP_DEFLATED, compresslevel=2) as archive:
            h = hashlib.sha256()
            with reviews.open("rb") as f, archive.open("reviews.csv","w",force_zip64=True) as target:
                for block in iter(lambda: f.read(2**20), b""):
                    h.update(block)
                    target.write(block)
            info = dict(mode="cpu_script_no_graph", repaired=repaired_hashes, result=result,
                        reviews_sha256=h.hexdigest(), repair_s=repair_s, convert_s=convert_s)
            archive.writestr("execution.json", json.dumps(info, sort_keys=True))


if __name__ == "__main__":
    main()
