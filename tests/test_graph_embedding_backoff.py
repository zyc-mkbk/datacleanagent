"""Exercise the target embedder copied into frozen graph replay without allocating a GPU."""
import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")

from graph.cell_runtime import CellRuntimeError, _encode_target_values
from graph.embedding import EmbeddingBatch, EmbeddingOutOfMemoryError


def run_fixture(tmp_path, name, backend, count=11):
    nodes = []
    for i in range(count):
        nodes.append({"node_type": "Row", "node_id": 2 * i})
        nodes.append({"node_type": "Value", "node_id": 2 * i + 1, "embedding_text": str(i)})
    path = tmp_path / (name + ".jsonl")
    path.write_text("".join(json.dumps(node) + "\n" for node in nodes))
    values = np.lib.format.open_memmap(tmp_path / (name + ".npy"), mode="w+", dtype=np.float16, shape=(2 * count, 2))
    _encode_target_values(path, values, backend, 8)
    return np.asarray(values).copy()


class LimitedEncoder:
    def __init__(self, limit, error=EmbeddingOutOfMemoryError):
        self.limit, self.error = limit, error
        self.calls = []
        self.accepted = []

    def encode(self, texts):
        self.calls.append(len(texts))
        if len(texts) > self.limit:
            raise self.error("synthetic")
        self.accepted.extend(texts)
        vectors = np.array([[1., 1.+int(text)] for text in texts], dtype=np.float32)
        return EmbeddingBatch(vectors / np.linalg.norm(vectors, axis=1, keepdims=True))


def test_target_oom_retries_pending_nodes_and_remembers_smaller_batches(tmp_path):
    large = LimitedEncoder(8)
    small = LimitedEncoder(2)
    expected = run_fixture(tmp_path, "large", large)
    actual = run_fixture(tmp_path, "small", small)
    assert small.calls == [8, 4, 2, 2, 2, 2, 2, 1]
    assert small.accepted == large.accepted == list(map(str, range(11)))
    np.testing.assert_array_equal(expected, actual)
    assert not np.any(actual[::2])  # The uninferred Row slots remain zero.


def test_oom_on_short_final_batch_uses_its_actual_size(tmp_path):
    encoder = LimitedEncoder(1)
    run_fixture(tmp_path, "tail", encoder, count=3)
    assert encoder.calls == [3, 1, 1, 1]


def test_target_oom_at_one_reports_exhaustion(tmp_path):
    encoder = LimitedEncoder(0)
    with pytest.raises(CellRuntimeError, match="batch size 1"):
        run_fixture(tmp_path, "oom", encoder)
    assert encoder.calls == [8, 4, 2, 1]


def test_target_other_errors_are_not_retried(tmp_path):
    encoder = LimitedEncoder(1, RuntimeError)
    with pytest.raises(RuntimeError, match="synthetic"):
        run_fixture(tmp_path, "bad", encoder)
    assert encoder.calls == [8]
