"""Two in-flight batches per CPU worker. Only the consumer owns the GPU."""
from __future__ import annotations

from collections import deque
import gc
import multiprocessing as mp
import os
import signal
import sys

import numpy as np
import torch

from .cell_sampling import TargetMaskedNeighborSampler
from .parallel_detection import FIELDS, _follow_parent, _width, _unpack


def _produce(parent, conn, cpu, indices, vectors, views):
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    _follow_parent(parent)
    os.sched_setaffinity(0, {cpu})
    samplers = [TargetMaskedNeighborSampler(v.graph, v.metadata, fanouts=v.fanouts) for v in views]
    try:
        while True:
            task = conn.recv()
            if task is None:
                return
            seq, slot, epoch, batches = task
            sizes = []
            pos = node = 0
            for sampler, view, batch in zip(samplers, views, batches, strict=True):
                if not len(batch):
                    sizes.append((0, 0, 0))
                    continue
                sample = sampler.sample(view.records, batch, seed=view.seed, epoch=epoch)
                ids = sample.node_id
                end = node + len(ids)
                if end > vectors.shape[1] or ids.min() < 0 or ids.max() >= len(view.node_values):
                    raise ValueError("invalid feature range")
                # Read only the frozen value vectors. Row embeddings must stay zero.
                rows = sample.node_type == 0
                dest = vectors[slot, node:end]
                np.take(view.node_values, np.where(rows, 0, ids), axis=0, out=dest, mode="clip")
                dest[rows] = 0
                node = end
                for key in FIELDS:
                    array = getattr(sample, key)
                    indices[slot, pos:pos+len(array)] = array
                    pos += len(array)
                sizes.append((len(ids), len(sample.edge_source), len(batch)))
            conn.send((seq, slot, sizes, pos, node))
    except EOFError:
        return
    finally:
        conn.close()


class OrderedTraining:
    def __init__(self, views, cpus, batch_size):
        self.views = views
        self.cpus = tuple(cpus)
        self.batch_size = batch_size
        self.workers = len(cpus) - 1
        self.jobs = []
        self.channels = []

    def __enter__(self):
        if (self.workers != 4 or len(set(self.cpus)) != 5 or self.batch_size != 64
                or not set(self.cpus) <= os.sched_getaffinity(0)):
            raise ValueError("invalid training allocation")
        if torch.cuda.is_initialized() or len(os.listdir("/proc/self/task")) != 1:
            raise RuntimeError("CPU workers need an isolated process before CUDA")
        dim = self.views[0].node_values.shape[1]
        if any(v.node_values.dtype != np.float16 or v.node_values.shape[1] != dim for v in self.views):
            raise ValueError("need frozen FP16 vectors")
        slots = 2*self.workers
        # At most B source and B target records, two endpoints and their fanout trees.
        width = max(_width(v.fanouts, 2*self.batch_size) for v in self.views)
        nodes = 4*self.batch_size * max(1 + int(np.cumprod(v.fanouts).sum()) for v in self.views)
        self.shared_bytes = slots*(width*8 + nodes*dim*2)
        if self.shared_bytes > min(2**30, int(.75 * free_shm())):
            raise RuntimeError("insufficient shared memory for bounded prefetch")
        ctx = mp.get_context("fork")
        a = ctx.RawArray("q", slots*width)
        b = ctx.RawArray("H", slots*nodes*dim)
        self.indices = np.frombuffer(a, np.int64).reshape(slots, width)
        self.vectors = np.frombuffer(b, np.float16).reshape(slots, nodes, dim)
        gc.collect()
        try:
            for cpu in self.cpus[:-1]:
                parent, child = ctx.Pipe()
                job = ctx.Process(target=_produce, daemon=True,
                                  args=(os.getpid(), child, cpu, self.indices, self.vectors, self.views))
                job.start()
                child.close()
                self.channels.append(parent)
                self.jobs.append(job)
            os.sched_setaffinity(0, {self.cpus[-1]})
            if torch.cuda.device_count() != 1:
                raise RuntimeError("expected one GPU")
            torch.cuda.set_per_process_memory_fraction(.45, 0)
            self.relations = [torch.from_numpy(np.array(v.relation_values, dtype=np.float32)).cuda()
                              for v in self.views]
            return self
        except BaseException:
            self.__exit__(*sys.exc_info())
            raise

    def batches(self, stream):
        pending = deque()
        iterator = enumerate(stream)

        def submit(slot):
            item = next(iterator, None)
            if item is None:
                return
            seq, task = item
            epoch, indices, _ = task
            if len(indices) != len(self.views) or sum(map(len, indices)) > 2*self.batch_size:
                raise ValueError("batch too large")
            channel = self.channels[slot % self.workers]
            channel.send((seq, slot, epoch, indices))
            pending.append((channel, seq, slot, task))

        for slot in range(2*self.workers):
            submit(slot)
        while pending:
            channel, seq, slot, task = pending.popleft()
            if not channel.poll(90):
                raise TimeoutError("no training sample received in 90 seconds")
            actual, bank, sizes, used, rows = channel.recv()
            if (actual, bank) != (seq, slot):
                raise RuntimeError("out-of-order training data")
            pos = node = 0
            pieces = []
            for (n, e, count), batch in zip(sizes, task[1], strict=True):
                if count != len(batch):
                    raise RuntimeError("wrong batch size")
                arrays = tuple(_unpack(self.indices[slot, pos:], n, e, count))
                pieces.append((arrays, self.vectors[slot, node:node+n]))
                pos += 3*n + 4*e + 3*count
                node += n
            if (pos, node) != (used, rows) or node > self.vectors.shape[1]:
                raise RuntimeError("incomplete sample")
            # Transfer is blocking and the caller finishes the step before slot reuse.
            yield task, pieces
            submit(slot)

    def logits(self, model, parts, view):
        arrays, values = parts[view]
        # Widen before the first model operation. No mixed-precision training.
        return model(torch.from_numpy(values).cuda().float(), self.relations[view],
                     *(torch.from_numpy(x).cuda() for x in arrays[1:]))

    def __exit__(self, kind, exc, tb):
        for ch in self.channels:
            try:
                ch.send(None)
            except OSError:
                pass
            ch.close()
        for job in self.jobs:
            job.join(2)
            if job.is_alive():
                job.terminate()
                job.join(2)
            if job.is_alive():
                job.kill()
                job.join()
        if kind is None and any(j.exitcode for j in self.jobs):
            raise RuntimeError("training sampler failed")


def free_shm():
    stat = os.statvfs("/dev/shm")
    return stat.f_bavail * stat.f_frsize
