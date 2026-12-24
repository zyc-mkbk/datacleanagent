import copy
import io
import hashlib
import json
from pathlib import Path
import tarfile

import pytest
from rounds import collect_archived, collect_live, summarize, PREFIX


def fixture():
    base='round_0001/'
    speed=dict(total_seconds=10,inference_seconds=8,cache_hit=False,prediction_cache_hit=False)
    prior=dict(speed,cache_hit=True)
    forecast=dict(speed,prediction_cache_hit=True)
    return {base+'round.json':dict(round=1,round_seconds=120,training_seconds=20,self_checks=1,fit_executed=True,
              agent=dict(duration_seconds=30,model_calls=10,tool_calls=9,input_tokens=1200,output_tokens=100)),
            base+'detection/detection_report.json':forecast,base+'train_detection/detection_report.json':prior,
            base+'candidate/detection/detection_report.json':speed,base+'candidate/train_detection/detection_report.json':speed.copy()}


def test_overlap():
    data=fixture()
    t=summarize('sample',data)['totals']
    assert t['detection']==20 and t['inference']==16 and t['remainder']==50 and t['tokens']==1300
    assert t['charged_detections']==2 and t['skipped_detections']==2
    data['round_0001/candidate/detection/detection_report.json'].pop('total_seconds')
    t=summarize('sample',data)['totals']
    assert t['detection'] is None and t['remainder']==70


def test_invalid():
    data=fixture()
    data['round_0001/round.json']['round_seconds']=60
    with pytest.raises(ValueError):summarize('sample',data)
    data=fixture()
    data['round_0001/round.json']['round']=2
    with pytest.raises(ValueError):summarize('sample',data)


def test_archive(tmp_path):
    tmp_path=tmp_path.resolve()
    files=fixture()
    name='sample.tar.gz'
    entries={}
    with tarfile.open(tmp_path/name,'w:gz') as tar:
        for k,v in files.items():
            p=tmp_path/k
            p.parent.mkdir(exist_ok=True,parents=True)
            raw=json.dumps(v).encode()
            p.write_bytes(raw)
            info=tarfile.TarInfo(PREFIX+k)
            info.size=len(raw)
            tar.addfile(info,io.BytesIO(raw))
            entries[info.name]=dict(size=len(raw),sha256=hashlib.sha256(raw).hexdigest())
    receipt=dict(key='sample',name=name,sha256=hashlib.sha256((tmp_path/name).read_bytes()).hexdigest(),files=len(entries))
    manifest=tmp_path/'sample.manifest.json'
    manifest.write_text(json.dumps(dict(receipt,entries=entries)))
    assert collect_archived(manifest,'sample',receipt)==collect_live(tmp_path)==files
    with pytest.raises(ValueError):collect_archived(manifest,'another',receipt)
    with (tmp_path/name).open('ab') as f:f.write(b'corrupt')
    with pytest.raises(ValueError):collect_archived(manifest,'sample',receipt)


def test_early_failure():
    data=fixture()
    rec=data['round_0001/round.json']
    rec.pop('training_seconds')
    rec.pop('fit_executed')
    rec['pipeline_status']='INVALID'
    invalid={k:v for k,v in data.items() if '/candidate/' not in k}
    assert summarize('sample',invalid)['totals']['training']==0
    assert summarize('sample',data)['totals']['training'] is None
