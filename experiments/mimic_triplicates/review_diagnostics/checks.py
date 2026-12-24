"""Synthetic parity and privacy checks against the production Train self-check."""
from itertools import product
from types import SimpleNamespace
import asyncio
import inspect
import json

import pytest
import original_pseudo
from agent import graph_val_runner as host
from workflow import graph_pseudo as trial


def accepted(fn, review, old, new):
    try:
        fn(review, old, new)
    except ValueError:
        return False
    return True


def test_decisions():
    fields = ['', '0', '0.00', ' 0 ', 'x', 'x\r\ny']
    n = 0
    for a,b,old,new in product(fields, repeat=4):
        for decision, confirmed in product(['error','clean','uncertain'], [False,True]):
            args = ((decision,a,b,confirmed),old,new)
            assert accepted(original_pseudo._check_review,*args) == accepted(trial._check_review,*args)
            n += 1
    assert n == 7776


@pytest.mark.parametrize('before,after,confirmed,hint', [
    ('missing', 'after-private', True, 'Train original_value'),
    ('before-private', 'missing', True, 'Train repaired_value'),
    ('missing', 'missing', True, 'Both Train'),
    ('before-private', 'after-private', False, 'Train change'),
])
def test_actual_feedback(tmp_path,monkeypatch,before,after,confirmed,hint):
    async def fail(*args):
        trial._check_review(('error',before,after,confirmed), 'before-private','after-private')
    monkeypatch.setattr(host, 'snapshot_code', lambda *args: 'dummy')
    runner=SimpleNamespace(
        config=SimpleNamespace(train_raw='train'), _inputs={'train':'x'}, workdir=tmp_path,
        _active=(tmp_path, SimpleNamespace(sha256='m'), {'predictions_sha256':'p'}),
        _checks=0, _train=fail)
    reply=asyncio.run(host.GraphValidationRunner._self_check(runner))
    assert not reply['train_passed'] and reply['error_type']=='ValueError'
    assert reply['review_error'].startswith(hint)
    entry=json.loads((tmp_path/'self_checks/check_0001.json').read_text())
    assert entry['result']==reply
    assert 'private' not in json.dumps(reply)
    assert str(tmp_path) not in json.dumps(reply)


@pytest.mark.parametrize('error', [
    ValueError('before-private'), ValueError('review original_value differs from raw input /tmp/private'),
    ValueError(['private']), ValueError('review original_value differs from raw input','private'),
    RuntimeError('review original_value differs from raw input'),
])
def test_unknown_is_silent(error):
    assert trial.train_review_hint(error) is None


def test_only_train():
    assert 'train_review_hint(' in inspect.getsource(host.GraphValidationRunner._self_check)
    assert 'train_review_hint(' not in inspect.getsource(host.GraphValidationRunner._round)
    assert 'train_review_hint(' not in inspect.getsource(host.GraphValidationRunner._prompt)
