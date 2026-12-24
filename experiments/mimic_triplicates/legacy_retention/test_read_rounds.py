import json
import os
from types import SimpleNamespace
import pytest
import pack_history as h
import read_rounds as rr
from test_history import tree


def mock(tmp_path, monkeypatch):
    row, a, b, _ = tree(tmp_path, monkeypatch)
    monkeypatch.setattr(h, 'HISTORY', tmp_path.resolve()/'historical-retention')
    h.handle(row, False)
    return h.HISTORY/row.key/'receipt.json', h.PACKS/(row.key + '.tar.gz')


def test_preview_verify_restore(tmp_path, monkeypatch):
    rc, _ = mock(tmp_path, monkeypatch)
    assert rr.read_rounds(rc) == (2, 2 << 20)
    assert rr.read_rounds(rc, 1, verify=True) == (1, 1 << 20)
    dest = tmp_path.resolve()/'empty'
    assert rr.read_rounds(rc, 2, output=dest) == (1, 1 << 20)
    files = [p for p in dest.rglob('*') if p.is_file()]
    assert len(files) == 1 and str(files[0].relative_to(dest)) == 'run/val/host/rounds/round_0002/candidate/train/review/combined_predictions.csv'
    assert files[0].read_bytes() == b'1' * (1 << 20)
    assert dest.stat().st_mode & 0o077 == 0 and files[0].stat().st_mode & 0o077 == 0


@pytest.mark.parametrize('error', ['changed_csv','bad_hash','missing','noncanonical','manifest','symlink','existing','space','round','digest'])
def test_refuse(tmp_path, monkeypatch, error):
    rc, arc = mock(tmp_path, monkeypatch)
    dest = tmp_path.resolve()/'output'
    pl = rc.with_name('plan.json')
    x = json.loads(pl.read_bytes())
    first = next(iter(x['files']))
    if error == 'changed_csv':
        x['files'][first]['sha256'] = '0' * 64
    elif error == 'bad_hash':
        with arc.open('r+b') as f:
            f.write(b'x')
    elif error == 'missing':
        x['files'].pop(first)
    elif error == 'noncanonical':
        x['files'][first+'/../x.csv'] = x['files'].pop(first)
    elif error == 'manifest':
        with next(h.PACKS.glob('*.manifest.json')).open('ab') as f:
            f.write(b' ')
    elif error == 'symlink':
        dest.symlink_to(tmp_path.resolve()/'nonexistent')
    elif error == 'existing':
        dest.mkdir()
    elif error == 'space':
        monkeypatch.setattr(rr.shutil, 'disk_usage', lambda p: SimpleNamespace(free=1))
    elif error == 'digest':
        real = rr.select
        def broken(*args):
            path, sig, items = real(*args)
            items[first]['sha256'] = '0' * 64
            return path, sig, items
        monkeypatch.setattr(rr, 'select', broken)
    pl.write_text(json.dumps(x))
    with pytest.raises((ValueError, OSError)):
        rr.read_rounds(rc, 99 if error == 'round' else None, output=dest)
    assert not list(tmp_path.glob('.restore-rounds-*'))
    if error == 'existing':
        assert not list(dest.iterdir())
    elif error == 'symlink':
        assert dest.is_symlink()
    else:
        assert not os.path.lexists(dest)
