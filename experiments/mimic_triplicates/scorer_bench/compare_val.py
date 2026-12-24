"""Read-only CPU check on eight already selected Val outputs. Never opens Test, agent or keys."""
from contextlib import contextmanager
from pathlib import Path
import argparse
import hashlib
import json
import os
import statistics
import time

from workflow import reference_evaluation as original
from workflow import harness_evaluation as equal
from trial.workflow import reference_evaluation as trial

HASH='61d1a6f7030d4a1c980d097bca64d27220c444228593452a7cc82333969d8ff7'

def read(path):
    return json.loads(path.read_bytes())

@contextmanager
def compare_with(module,force_disk=False):
    fn=equal._compare_file
    auto=module._use_disk_assisted
    try:
        equal._compare_file=module._compare_file
        if force_disk:
            module._use_disk_assisted=lambda a,b: True
        yield
    finally:
        equal._compare_file=fn
        module._use_disk_assisted=auto

def bench(label, cfg, outputs, recorded, disk, repeats):
    keymap=equal.load_evaluation_manifest(Path(cfg['evaluation_manifest']),Path(cfg['validation_gold']))
    package=outputs/'validation/result'
    val=Path(cfg['validation_gold'])
    assert val.relative_to(Path(cfg['train_raw']).parents[1]).as_posix()=='validation/reference'
    assert 'test' not in package.parts and package.is_dir()
    evidence={'profile':label,'disk_forced':disk,'original_seconds':[],'proposed_seconds':[]}
    reference=None
    for i in range(repeats):
        items=[('original',original),('proposed',trial)]
        if i%2==1:
            items.reverse()
        for name,module in items:
            with compare_with(module,disk):
                start=time.perf_counter()
                report=equal.score_equal_weight_reference_directory(package,val,keymap)
                evidence[name+'_seconds'].append(round(time.perf_counter()-start,4))
            if reference is None:
                reference=report
                assert recorded['metrics']==report['metrics'],f'{label}: differs from original Val metrics'
                assert report['metrics']['file_coverage']==1 and report['status']=='SUCCESS'
            if reference!=report:
                raise RuntimeError(label+' full report mismatch')
    evidence.update(full_report_match=True,recorded_metrics_match=True,
                    files=len(report['file_reports']),rows=sum(r['reference_rows'] for r in report['file_reports']),
                    full_key_rows=sum(r['reference_rows'] for r in report['file_reports'] if set(r['per_column'])==set(r['key_columns'])),
                    speedup=round(statistics.median(evidence['original_seconds'])/statistics.median(evidence['proposed_seconds']),3))
    return evidence

if __name__=='__main__':
    os.umask(0o077)
    cli=argparse.ArgumentParser()
    cli.add_argument('--pins',required=True,type=Path)
    cli.add_argument('--repeats',type=int,default=2)
    cli.add_argument('--force-disk',action='store_true')
    args=cli.parse_args()
    assert hashlib.sha256(Path(original.__file__).read_bytes()).hexdigest()==HASH
    for path in sorted(args.pins.glob('*.json')):
        pin=read(path)
        name=pin['profile']
        src=Path(pin['source'])
        p=src/'config.json'
        assert hashlib.sha256(p.read_bytes()).hexdigest()==pin['config_sha256']
        cfg=read(p)
        outputs=(src/'best_recovery' if name=='k29-4p7' else src)/'val/host/final_replay'
        print(json.dumps(bench(name,cfg,outputs,read(outputs/'val_score.json'),args.force_disk,args.repeats)),flush=True)

