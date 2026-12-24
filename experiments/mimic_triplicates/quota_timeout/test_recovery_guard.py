"""The only exceptional scheduling edge is bound to the actual K29 interruption and a successful post-Val child."""
import json
from pathlib import Path
import pytest
import early_stop as e
import layout as l
import runner, replay, report

def synthetic(tmp_path,monkeypatch):
    root=tmp_path.resolve()
    monkeypatch.setattr(l,'ROOT',root/'runs')
    monkeypatch.setattr(e,'JOB',root/'job')
    r=l.Run.parse(e.KEY)
    pins=dict(e.PIN)
    monkeypatch.setattr(e,'PIN',pins)
    def snap(p,v):
        l.save(p,v)
        return l.digest(p)
    for key,name in [('release','app'),('ops','ops_slots')]:
        pins[key]=snap(e.JOB/(name+'.sha256'),{'kind':key})
    for field,path in [('manifest','val/host/run_manifest.json'),('selection','val/host/selection.json'),
                       ('round','val/host/rounds/round_0009/round.json'),('config','config.json')]:
        pins[field]=snap(r.exp/path,{'kind':field})
    pins['process']=snap(r.meta/'val.process.json',dict(run=e.KEY,exit=1,phase='val'))
    pins['start']=snap(r.meta/'val.start.json',dict(run=e.KEY))
    pins['failure']=snap(r.meta/'val.interrupted.json',dict(status='FAILED',rounds=9))
    w=dict(status='SUCCESS_REPRODUCIBLE',selected_code_round=9,rounds=9,stop_reason=e.REASON,
           best_score=e.SCORE,reproducible_score=e.SCORE,code_sha256=pins['code'],model_sha256=pins['model'],
           revoked_versions=73,rejected_replays=0,standalone_identical=True,standalone_check='PASS',
           diagnosis='COMPLETE',frozen_manifest_sha256='f'*64,
           script_optimization=dict(status='ORIGINAL',reason='no_safe_sites',model_turns=0,selected_sha256=pins['code']))
    note=dict(run=e.KEY,reason=e.REASON,source=pins,status='VERIFIED',sha256=snap(r.host/'run_report.json',w),
              frozen_metrics=snap(r.host/'final_replay/feedback_cell_metrics.json',{'final':True}),
              feedback_metrics=snap(r.host/'rounds/round_0009/feedback_cell_metrics.json',{'final':True}),
              frozen='f'*64,checks=dict(reconstructed=12,train=40,validation=40,review_files=2,final=True,no_test=True))
    h=snap(r.meta/'val.recovery.json',note)
    assert runner.status(r,'val')=='failed'
    l.save(r.meta/'val.recovery.process.json',dict(run=e.KEY,phase='postval',exit=0,proof=h))
    return r,w

def test_specific_early_stop(tmp_path,monkeypatch):
    r,w=synthetic(tmp_path,monkeypatch)
    assert runner.status(r,'val')=='done' and e.recovered(r,deep=True)
    assert not (r.meta/'val.exit.json').exists() and l.read(r.meta/'val.process.json')['exit']==1
    assert '提前结束' in report.FLAGS[r.key]
    replay.eligible(r)
    replay.reserve(r,{'n':1})
    with pytest.raises(RuntimeError):replay.eligible(r)
    assert not e.recovered(l.Run('k29-1p6',3))

@pytest.mark.parametrize('f',['val.process.json','val.start.json','val.interrupted.json','val.recovery.json','val.recovery.process.json','val.exit.json'])
def test_missing_or_invented_proof(tmp_path,monkeypatch,f):
    r,_=synthetic(tmp_path,monkeypatch)
    l.save(r.meta/f,dict(run=r.key,phase='val',exit=1,extra=True),replace=True)
    assert not e.recovered(r)
    with pytest.raises(RuntimeError):replay.eligible(r)

@pytest.mark.parametrize('f',['selection.json','run_manifest.json','run_report.json','rounds/round_0009/round.json','final_replay/feedback_cell_metrics.json','rounds/round_0009/feedback_cell_metrics.json'])
def test_wrong_immutable_source(tmp_path,monkeypatch,f):
    r,w=synthetic(tmp_path,monkeypatch)
    l.save(r.host/f,dict(invalid=True),replace=True)
    assert not e.recovered(r,True)
    with pytest.raises(RuntimeError):replay.eligible(r)

@pytest.mark.parametrize('key,val',[('status','FAILED'),('rounds',10),('selected_code_round',2),('reproducible_score',.886135),('model_sha256','x'),('code_sha256','y'),('revoked_versions',0),('diagnosis','FAILED'),('rejected_replays',1),('standalone_check','ERROR'),('standalone_identical',False)])
def test_recovery_required_fields(tmp_path,monkeypatch,key,val):
    r,w=synthetic(tmp_path,monkeypatch)
    assert e.checked(w)
    assert not e.checked({**w,key:val})
