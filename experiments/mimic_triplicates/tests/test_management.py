import copy
import json
import os
from pathlib import Path
import pytest
import archive as ar
import layout as m
import runner
import report

def sample(tmp_path,monkeypatch):
    root=tmp_path.resolve()/'root'
    monkeypatch.setattr(ar,'ROOT',root)
    monkeypatch.setattr(m,'ROOT',root)
    monkeypatch.setattr(ar,'GIB',1)
    r=m.Run('i48-1p6',3)
    for path in ['config.json','prompt.md','val/host/test_reservation.json','val/host/run_report.json',
                 'test/host/run_report.json','test/host/test_started.json','test/host/error_metrics/final.json',
                 'val/agent_workdir/目录/notes.csv','test/host/test_result_package/result.csv']:
        m.save(r.exp/path,dict(test=path))
    m.save(r.meta/'test.success.json',dict(ok=True))
    m.save(r.meta/'result.json',dict(score=.9))
    (r.exp/'empty').mkdir()
    return r,{'records/result.json':r.meta/'result.json'}

def test_archive_and_restore_hash(tmp_path,monkeypatch):
    r,extras=sample(tmp_path,monkeypatch)
    out=ar.ROOT/'archives'
    record,content=ar.publish(out,r.key,r.exp,extras)
    check=m.read(out/(r.key+'.manifest.json'))['entries']
    archive=out/record['name']
    ar.verify(archive,check)
    modified=copy.deepcopy(check)
    modified['run/prompt.md']['sha256']='0'*64
    with pytest.raises(RuntimeError):ar.verify(archive,modified)
    with pytest.raises(RuntimeError):ar.publish(out,r.key,r.exp,extras)
    ar.compact(r,content,extras,record)
    assert (r.host/'test_reservation.json').is_file()
    assert not (r.exp/'empty').exists()
    assert m.digest(archive)==record['sha256']
    assert check['run/empty']['kind']=='dir'
    assert m.read(r.exp/'result.json')['score']==.9

def test_changed_source_retained(tmp_path,monkeypatch):
    r,extras=sample(tmp_path,monkeypatch)
    record,content=ar.publish(ar.ROOT/'archives',r.key,r.exp,extras)
    (r.exp/'prompt.md').write_text('changed')
    with pytest.raises(RuntimeError):ar.compact(r,content,extras,record)
    assert (r.exp/'prompt.md').read_text()=='changed'
    assert (r.exp/'empty').is_dir()
    with pytest.raises(RuntimeError):ar.compact(m.Run('n18-4p7',2),content,extras,record)
    with pytest.raises(RuntimeError):ar.compact(m.Run('k29-1p6',1),content,extras,record)

def test_link_and_path_rejected(tmp_path,monkeypatch):
    r,extras=sample(tmp_path,monkeypatch)
    (r.exp/'x').symlink_to(r.exp/'prompt.md')
    with pytest.raises(RuntimeError):ar.publish(ar.ROOT/'archives',r.key,r.exp,extras)
    for bad in ('../x','x/../../y','/abs','a//b','.',''):
        with pytest.raises(RuntimeError):ar.safe(bad)
    assert (r.exp/'prompt.md').exists()

def test_one_of_each():
    states={r.key:{s:'pending' for s in ('val','test','archive')} for r in m.BATCH}
    first=m.BATCH[0]
    states[first.key].update(val='done',test='active')
    assert runner.options(states,'test')==[]
    assert runner.options(states,'val')[0].key=='i48-1p6.r2'
    assert all(r.rep==2 for r in runner.options(states,'val'))
    states['i48-1p6.r2'].update(val='active')
    assert runner.options(states,'val')==[]
    states['i48-1p6.r2'].update(val='done')
    assert runner.options(states,'test')==[]
    states[first.key]['test']='done'
    assert runner.options(states,'test')[0].key=='i48-1p6.r2'
    assert runner.options(states,'archive')==[first]
    assert m.Run('n18-4p7',3) in runner.options(states,'val')
    states['i48-1p6.r2']['test']='failed'
    assert m.Run('i48-1p6',3) not in runner.options(states,'val')
    assert runner.options(states,'test')==[]

def test_results_are_paired_and_complete():
    cases=[]
    for i in (1,2,3):
        vals={k:float(i)/10 for k in report.METRICS+report.EFF}
        cases.append(dict(key='i48-1p6.r'+str(i),test_source=str(i),val_source=str(i),profile='i48-1p6',rep=i,**vals))
    assert report.aggregate(cases[:2])[0]['test_score_mean'] is None
    group=report.aggregate(cases)[0]
    assert group['test_score_mean']==pytest.approx(.2)
    assert group['test_score_sd']==pytest.approx(.1)
    with pytest.raises(RuntimeError):report.aggregate(cases+cases[:1])
    cases[1]['test_source']='3'
    with pytest.raises(RuntimeError):report.aggregate(cases)

def test_offline_env_is_unprivileged(monkeypatch):
    monkeypatch.setenv('OPENAI_API_KEY','not-an-api-key')
    monkeypatch.setenv('MINIMAX_API_KEY','secret')
    env=m.environment()
    assert not any(k in env for k in ['OPENAI_API_KEYS_JSON','OPENAI_API_KEY','MINIMAX_API_KEY','DCA_MODEL_CONFIG'])
    assert env['CUDA_VISIBLE_DEVICES']=='' and env['DCA_SKIP_LOCAL_MODEL_CONFIG']=='1'


def test_restore_whole_run_without_overwriting(tmp_path,monkeypatch):
    from unpack import restore
    r,extras=sample(tmp_path,monkeypatch)
    folder=ar.ROOT/'archives'
    receipt,content=ar.publish(folder,r.key,r.exp,extras)
    index=folder/(r.key+'.manifest.json')
    out=ar.ROOT/'restored'
    assert restore(index)==(r.key,receipt['files'])
    assert restore(index,out)==(r.key,receipt['files'])
    assert (out/'run/empty').is_dir()
    for name,(path,_) in content.items():
        if path.is_file():
            assert (out/name).read_bytes()==path.read_bytes()
    with pytest.raises(ValueError):restore(index,out)
    artifact=folder/receipt['name']
    raw=artifact.read_bytes()
    artifact.write_bytes(raw[:len(raw)//2])
    with pytest.raises(ValueError):restore(index,out.parent/'bad')
    assert not (out.parent/'bad').exists()

