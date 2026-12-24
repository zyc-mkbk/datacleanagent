"""Single-GPU detection with bounded online sampling, isolated from the Agent process."""
from __future__ import annotations

import csv
import ctypes
import gc
import json
import multiprocessing as mp
from multiprocessing.connection import wait
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import numpy as np

WORKERS = 14
BATCH = 64
FIELDS = ("node_id", "node_type", "table_id", "edge_source", "edge_target",
          "edge_relation", "edge_hop", "target_row", "target_value", "target_relation")
CSV_HEADER = ("table", "raw_row_index", "column", "dirty_score", "threshold", "prediction")


def _follow_parent(pid):
    if ctypes.CDLL(None).prctl(1, signal.SIGTERM) != 0 or os.getppid() != pid:
        raise RuntimeError("sampler supervisor unavailable")


def _producer(parent, channel, cpu, shared, sampler, records, seed):
    _follow_parent(parent)
    os.sched_setaffinity(0, {cpu})
    while True:
        task = channel.recv()
        if task is None:
            return
        offset, size, slot = task
        batch = sampler.sample(records, np.arange(offset, offset + size, dtype=np.int64),
                               seed=seed, epoch=0)
        pos = 0
        for field in FIELDS:
            x = getattr(batch, field)
            shared[slot, pos:pos + len(x)] = x
            pos += len(x)
        channel.send((*task, len(batch.node_id), len(batch.edge_source)))


def _width(fanouts, batch_size):
    edges, frontier = 0, 2
    for fanout in fanouts:
        frontier *= int(fanout)
        edges += frontier
    return batch_size * (3 * (2 + edges) + 4 * edges + 3)


def _unpack(row, n, e, size):
    pos = 0
    for length in (n, n, n, e, e, e, e, size, size, size):
        yield row[pos:pos + length]
        pos += length
    if pos > len(row):
        raise RuntimeError("shared batch overflow")


def _sample_windows(count):
    # Complete, batch-aligned windows, including the true final partial batch.
    full = count // BATCH
    offsets = {j * BATCH for i in np.linspace(0, max(0, full - 4), 24, dtype=int)
               for j in range(int(i), min(int(i) + 4, full))}
    if count % BATCH:
        offsets.add(full * BATCH)
    return sorted(offsets)


def _cpus():
    permitted = os.sched_getaffinity(0)
    # Prefer independent physical cores on socket 1. Reserve other cores for
    # the main process, the simultaneous ICU script and unrelated server work.
    preferred = [21,24,29,32,33,34,25,27,28,30,31,35,23,36,39]
    if not set(preferred) <= permitted:
        raise RuntimeError("approved sampling CPUs unavailable")
    return preferred


class Producers:
    def __init__(self, data):
        from .cell_sampling import TargetMaskedNeighborSampler
        import torch
        if torch.cuda.is_initialized() or len(os.listdir("/proc/self/task")) != 1:
            raise RuntimeError("CPU workers must start in a fresh single-threaded process before CUDA")
        self.context = mp.get_context("fork")
        self.sampler = TargetMaskedNeighborSampler(data.graph, data.metadata, fanouts=data.fanouts)
        self.records, self.seed = data.records, data.seed
        width = _width(data.fanouts, BATCH)
        self.storage = self.context.RawArray("q", 2 * WORKERS * width)
        self.shared = np.frombuffer(self.storage, dtype=np.int64).reshape(2 * WORKERS, width)
        self.jobs, self.channels = [], []

    def __enter__(self):
        cpus = _cpus()
        try:
            for cpu in cpus[:WORKERS]:
                par, sub = self.context.Pipe()
                job = self.context.Process(target=_producer, daemon=True,
                       args=(os.getpid(), sub, cpu, self.shared, self.sampler, self.records, self.seed))
                job.start()
                sub.close()
                self.channels.append(par)
                self.jobs.append(job)
            os.sched_setaffinity(0, {cpus[-1]})
            return self
        except BaseException:
            self.__exit__(*sys.exc_info())
            raise

    def __exit__(self, typ, exc, tb):
        for channel in self.channels:
            try:
                channel.send(None)
            except (OSError, EOFError):
                pass
            channel.close()
        for job in self.jobs:
            job.join(timeout=1)
            if job.is_alive():
                job.terminate()
                job.join(timeout=2)
            if job.is_alive():
                job.kill()
                job.join()
        if typ is None and any(job.exitcode for job in self.jobs):
            raise RuntimeError("sampling worker failed")

    def batches(self, offsets, count, upload):
        # A slot is reusable only after synchronous transfer to the GPU.
        it = iter(offsets)
        pending = {}
        def submit(ch, slot):
            at = next(it, None)
            if at is None:
                return
            size = min(BATCH, count - at)
            if size <= 0 or slot in pending:
                raise RuntimeError("invalid dispatch")
            pending[slot] = (ch, at, size)
            ch.send((at, size, slot))
        for depth in range(2):
            for i, ch in enumerate(self.channels):
                submit(ch, 2*i + depth)
        while pending:
            ready = wait(self.channels, timeout=90)
            if not ready:
                raise RuntimeError("sampling made no progress for 90s")
            for ch in ready:
                at, size, slot, n, e = ch.recv()
                if pending.pop(slot) != (ch, at, size):
                    raise RuntimeError("sampling result sequence mismatch")
                tensors = upload(_unpack(self.shared[slot], n, e, size))
                submit(ch, slot)
                yield at, size, tensors


def _infer(data, model, bundle, output, *, probe):
    import torch
    count = len(data.records)
    threshold = float(bundle["threshold"])
    windows = _sample_windows(count)
    checks = windows if probe else sorted({windows[0], windows[len(windows)//2], windows[-1]})
    offsets = windows if probe else range(0, count, BATCH)
    gc.collect()
    gc.freeze()
    with Producers(data) as pool, torch.no_grad():
        if torch.cuda.device_count() != 1:
            raise RuntimeError("exactly one GPU required")
        model = model.eval().to("cuda")
        values = torch.from_numpy(np.array(data.node_values)).to(device="cuda", dtype=torch.float32)
        values[torch.from_numpy(data.metadata.node_type == 0).to("cuda")] = 0.
        relations = torch.from_numpy(np.array(data.relation_values, dtype=np.float32)).to("cuda")
        def upload(fields):
            return tuple(torch.as_tensor(x, dtype=torch.int64, device="cuda") for x in fields)
        def reference(at):
            ix = np.arange(at, min(at+BATCH, count))
            return torch.sigmoid(data.logits(model, ix)).cpu().numpy()
        reference(0)
        start_ref = time.monotonic()
        ref = {at: reference(at) for at in checks}
        reference_s = time.monotonic() - start_ref
        start = time.monotonic()
        next_index = 0
        pending = {}
        done = changed = 0
        max_abs = 0.0
        with output.open("x", encoding="utf-8", newline="") as fp:
            writer = csv.writer(fp)
            writer.writerow(CSV_HEADER)
            for at, size, args in pool.batches(offsets, count, upload):
                scores = torch.sigmoid(model(values[args[0]], relations, *args[1:])).cpu().numpy()
                if scores.shape != (size,) or not np.isfinite(scores).all() or at in pending:
                    raise RuntimeError("invalid detector output")
                if at in ref:
                    previous = ref[at]
                    delta = float(np.max(np.abs(previous - scores)))
                    max_abs = max(delta, max_abs)
                    changed += int(np.count_nonzero((previous.astype(np.float64) >= threshold) !=
                                                    (scores.astype(np.float64) >= threshold)))
                    if not np.isfinite(previous).all() or changed or delta > 1e-5:
                        raise RuntimeError("parallel inference parity failed")
                pending[at] = scores
                while next_index < len(offsets) and offsets[next_index] in pending:
                    pos = offsets[next_index]
                    for idx, score in enumerate(pending.pop(pos), pos):
                        prob = float(score)
                        writer.writerow((*data.coordinates[idx], prob, threshold, int(prob >= threshold)))
                        done += 1
                    next_index += 1
                if done and done % 16384 == 0:
                    fp.flush()
            if next_index != len(offsets) or pending or done != sum(min(BATCH, count-at) for at in offsets):
                raise RuntimeError("incomplete or out-of-order predictions")
        elapsed = time.monotonic() - start
        if probe:
            # Validate the actual serialization and original coordinate order.
            with output.open(encoding="utf-8", newline="") as fp:
                reader = csv.reader(fp)
                if tuple(next(reader)) != CSV_HEADER:
                    raise RuntimeError("prediction header mismatch")
                for pos in offsets:
                    for idx, old in enumerate(ref[pos], pos):
                        row = next(reader)
                        if (tuple(row[:3]) != tuple(map(str, data.coordinates[idx])) or
                            int(row[-1]) != int(float(old) >= threshold) or
                            abs(float(old) - float(row[3])) > 1e-5 or float(row[4]) != threshold):
                            raise RuntimeError("serialized prediction mismatch")
                if next(reader, None) is not None:
                    raise RuntimeError("extra predictions")
        return dict(sampling_workers=WORKERS, gpu_count=1, inference_batch_size=BATCH,
                    observation_count=done, checked_cells=sum(len(v) for v in ref.values()),
                    alarm_differences=changed, max_probability_delta=max_abs,
                    reference_seconds=round(reference_s, 4), inference_seconds=round(elapsed, 4),
                    cells_per_second=round(done / elapsed, 1),
                    allocated_mib=round(torch.cuda.max_memory_allocated()/2**20))


def _execute(spec):
    import torch
    from .cell_runtime import (_isolated_output, _new_output, _sha256, _write_json,
                               prepare_target, load_model_bundle)
    start = time.monotonic()
    _follow_parent(spec["parent"])
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    raw, root, features, out = (Path(spec[k]).resolve() for k in
                                ("raw_dir", "model_bundle", "prepared_features", "output_dir"))
    if spec["device"] != "cuda" or spec["batch_size"] != BATCH or not features.is_dir():
        raise ValueError("parallel detector requires cached target features and CUDA")
    out = _new_output(_isolated_output(out, raw, root, features, spec["embedding_model_dir"]))
    bundle, model = load_model_bundle(root, device="cpu")
    data = prepare_target(raw_dir=raw, bundle_root=root, bundle=bundle, output_dir=out,
                          embedding_backend=None, device="cpu", seed=spec["seed"],
                          batch_size=BATCH, prepared_features=features)
    probe = spec["probe"]
    dest = out / ("sample.csv" if probe else "predictions.csv")
    metrics = _infer(data, model, bundle, dest, probe=probe)
    if not probe and metrics["observation_count"] != len(data.records):
        raise RuntimeError("partial detection")
    _write_json(out / ("sample.json" if probe else "detection_report.json"), dict(
        status="SUCCESS", predictions=str(dest), model_sha256=bundle["files"]["weights.pt"],
        model_manifest_sha256=_sha256(root/"model_manifest.json"), labels_used=False,
        probe=probe, total_seconds=round(time.monotonic()-start, 3), **metrics))


def _invoke(*, raw_dir, model_bundle, output_dir, device, seed, batch_size,
            embedding_model_dir, prepared_features, embedding_backend=None, probe=False):
    if embedding_backend is not None or not prepared_features:
        raise ValueError("uncached or injected encoders are unsupported")
    spec = dict(raw_dir=str(raw_dir), model_bundle=str(model_bundle), output_dir=str(output_dir),
                device=device, seed=seed, batch_size=batch_size, embedding_model_dir=str(embedding_model_dir),
                prepared_features=str(prepared_features), parent=os.getpid(), probe=probe)
    root = Path(__file__).resolve().parents[1]
    allow = ("PATH", "HOME", "LANG", "TMPDIR", "LD_LIBRARY_PATH", "CUDA_DEVICE_ORDER",
             "CUDA_VISIBLE_DEVICES", "PYTORCH_CUDA_ALLOC_CONF")
    env = {k: os.environ[k] for k in allow if k in os.environ}
    env.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1", DCA_SKIP_LOCAL_MODEL_CONFIG="1")
    subprocess.run([sys.executable, "-B", "-m", "graph.parallel_detection"], input=json.dumps(spec),
                   cwd=root, env=env, text=True, check=True)
    return json.loads((Path(output_dir) / ("sample.json" if probe else "detection_report.json")).read_bytes())


def run_detection(**kwargs):
    return _invoke(**kwargs)


if __name__ == "__main__":
    _execute(json.load(sys.stdin))
