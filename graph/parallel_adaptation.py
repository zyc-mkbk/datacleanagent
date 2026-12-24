"""Run ordered CPU graph sampling for one optimizer in a fresh CUDA process.

The host alone prepares cache entries. The trainer receives only the current
raw/repaired inputs, their evidence, the source folds and the parent detector.
"""
from __future__ import annotations

import gc
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from .cell_adaptation import _verify_views
from .cell_runtime import _json, _sha256
from .parallel_detection import _cpus, _follow_parent


WORKERS = 4


def _choose_cpus():
    """Reuse distinct physical cores from the inference allocation, after inference exits."""
    allowed = _cpus()

    def sample():
        stat = {}
        for line in Path("/proc/stat").read_text().splitlines():
            key, *cols = line.split()
            if key.startswith("cpu") and key[3:].isdigit():
                values = list(map(int, cols[:8]))
                stat[int(key[3:])] = (sum(values), values[3] + values[4])
        return stat

    before = sample()
    time.sleep(.35)
    after = sample()

    def load(cpu):
        siblings = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list")
        threads = tuple(map(int, siblings.read_text().strip().split(",")))
        return sum(1 - (after[i][1] - before[i][1]) / max(1, after[i][0] - before[i][0])
                   for i in threads)

    return sorted(allowed, key=load)[:WORKERS + 1]


class PreparedViews:
    """Recheck the host-bound immutable feature directory before mapping it."""
    def __init__(self, entries, expected):
        self.entries = entries
        self.expected = expected

    def features(self, raw, model, split):
        from workflow.graph_target_cache import _FEATURES, _digest, _hashes
        entry = self.entries[split]
        path = Path(entry["path"])
        meta = path / "cache_manifest.json"
        if (path.resolve() != path or meta.is_symlink() or not meta.is_file()
                or _sha256(meta) != entry["manifest"] or str(raw.resolve()) != entry["raw"]):
            raise ValueError("invalid adaptation feature binding")
        record = _json(meta)
        identity = record["identity"]
        view = "raw" if split == "validation" else "repaired"
        if (identity["split"] != split or identity["raw_sha256"] != self.expected[view]
                or _digest(identity) != path.name or record["files"] != _hashes(path, _FEATURES)):
            raise ValueError("adaptation feature identity changed")
        return path, entry["hit"]


def run_adaptation(*, target_cache, embedding_backend=None, **kwargs):
    """Prepare features outside the forking process. Never serialize the host config."""
    import torch
    if (target_cache is None or embedding_backend is not None or kwargs["device"] != "cuda"
            or kwargs["batch_size"] != 64 or not os.environ.get("CUDA_VISIBLE_DEVICES")):
        raise ValueError("parallel adaptation requires one assigned GPU and target cache")
    raw = Path(kwargs["original_raw_dir"]).resolve()
    repaired = Path(kwargs["target_raw_dir"]).resolve()
    pseudo = Path(kwargs["pseudo_cells"]).resolve()
    expected = kwargs["expected_views"]
    _verify_views(expected, raw, repaired, pseudo)
    root = Path(kwargs["parent_bundle"]).resolve()
    entries = {}
    since = time.monotonic()
    for split, path in (("validation", raw), ("repaired", repaired)):
        if split == "repaired" and expected["repaired"] is None:
            continue
        feature, hit = target_cache.features(path, root, split)
        entries[split] = dict(path=str(feature), raw=str(path), hit=hit,
                              manifest=_sha256(feature / "cache_manifest.json"))
    # A repaired view may have needed the embedding encoder. Release its CUDA pool
    # before launching the trainer, which uses the same single card.
    gc.collect()
    if torch.cuda.is_initialized():
        torch.cuda.empty_cache()
    spec = dict(parent=os.getpid(), entries=entries, args=kwargs,
                prepare_seconds=round(time.monotonic()-since, 3))
    allow = ("HOME", "PATH", "LANG", "TZ", "TMPDIR", "LD_LIBRARY_PATH", "CUDA_DEVICE_ORDER",
             "CUDA_VISIBLE_DEVICES", "PYTORCH_CUDA_ALLOC_CONF")
    env = {k: os.environ[k] for k in allow if k in os.environ}
    env.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1", DCA_SKIP_LOCAL_MODEL_CONFIG="1",
               TRANSFORMERS_OFFLINE="1", HF_HUB_OFFLINE="1")
    proc = subprocess.run([sys.executable, "-Bu", "-m", "graph.parallel_adaptation"],
                          input=json.dumps(spec, default=str), text=True,
                          cwd=Path(__file__).resolve().parents[1], env=env)
    if proc.returncode:
        raise RuntimeError(f"parallel adaptation failed with exit code {proc.returncode}")
    out = Path(kwargs["output_dir"])
    report = _json(out / "adaptation_report.json")
    if (report.get("sampling_workers") != WORKERS or report.get("ordered_steps") is not True
            or report.get("optimizer_steps") != ((report["pseudo_count"]+63)//64)*kwargs["epochs"]):
        raise ValueError("parallel adaptation did not finish every step")
    return report


def _execute(spec):
    from .cell_adaptation import run_adaptation as fit
    _follow_parent(spec["parent"])
    if not sys.platform.startswith("linux") or len(os.environ["CUDA_VISIBLE_DEVICES"].split(",")) != 1:
        raise ValueError("expected a single assigned Linux CUDA device")
    args = spec["args"]
    cache = PreparedViews(spec["entries"], args["expected_views"])
    fit(**args, target_cache=cache, _training_cpus=_choose_cpus(),
        _feature_seconds=spec["prepare_seconds"])


if __name__ == "__main__":
    os.umask(0o077)
    _execute(json.load(sys.stdin))
