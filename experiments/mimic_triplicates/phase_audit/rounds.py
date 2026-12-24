"""Read only completed Val round receipts and detection timing from disk or a verified archive."""
from __future__ import annotations
from pathlib import Path
from collections import defaultdict
import hashlib
import json
import math
import re
import tarfile

PREFIX = 'run/val/host/rounds/'
RELATIVE = re.compile(r'round_([0-9]{4})/(round[.]json|(?:(?:fallback|candidate)/)?(?:train_detection|detection)/detection_report[.]json)')
MAX_METADATA=8*1024*1024


def collect_live(root):
    out={}
    for receipt in sorted(root.glob('round_*/round.json')):
        for f in [receipt,*sorted(receipt.parent.rglob('detection_report.json'))]:
            rel=f.relative_to(root).as_posix()
            if not RELATIVE.fullmatch(rel) or f.resolve()!=f or f.stat().st_size>MAX_METADATA:
                raise ValueError('unrecognized timing data')
            out[rel]=json.loads(f.read_bytes())
    return out


def collect_archived(index, key, receipt):
    manifest=json.loads(index.read_bytes())
    if not (manifest['key']==key==receipt['key'] and manifest['sha256']==receipt['sha256']
            and manifest['name']==key+'.tar.gz' and manifest['files']==receipt['files']):
        raise ValueError('unbound archive')
    archive=index.parent/manifest['name']
    if archive.resolve()!=archive or not archive.is_file():
        raise ValueError('invalid archive')
    wanted={name:info for name,info in manifest['entries'].items()
            if name.startswith(PREFIX) and RELATIVE.fullmatch(name[len(PREFIX):])}
    out={}
    with archive.open('rb') as raw:
        if hashlib.file_digest(raw,'sha256').hexdigest()!=receipt['sha256']:
            raise ValueError('archive mismatch')
    with tarfile.open(archive,mode='r|gz',bufsize=1024*1024) as tar:
        for item in tar:
            if item.name not in wanted:
                continue
            info=wanted[item.name]
            path=item.name[len(PREFIX):]
            if (path in out or not item.isreg() or item.issparse() or
                    item.size!=info['size'] or item.size>MAX_METADATA):
                raise ValueError('invalid timing metadata')
            with tar.extractfile(item) as stream:
                data=stream.read()
            if hashlib.sha256(data).hexdigest()!=info['sha256']:
                raise ValueError('metadata mismatch')
            out[path]=json.loads(data)
    if len(out)!=len(wanted):
        raise ValueError('partial archive')
    return out


def number(x):
    if type(x) not in (int,float) or not math.isfinite(x) or x<0:
        raise ValueError('invalid elapsed time')
    return x


def summarize(key, data):
    groups=defaultdict(dict)
    for path,record in data.items():
        n,field=RELATIVE.fullmatch(path).groups()
        groups[int(n)][field]=record
    rows=[]
    for i,records in sorted(groups.items()):
        if 'round.json' not in records:
            continue
        rec=records.pop('round.json')
        if rec['round']!=i or i!=len(rows)+1:
            raise ValueError('nonconsecutive rounds')
        if not {'train_detection/detection_report.json','detection/detection_report.json'}<=records.keys():
            raise ValueError('missing detection records')
        live=[o for o in records.values() if not o.get('cache_hit') and not o.get('prediction_cache_hit')]
        new=sum(number(o['total_seconds']) for o in live) if all('total_seconds' in o for o in live) else None
        inference=sum(number(o['inference_seconds']) for o in live) if all('inference_seconds' in o for o in live) else None
        total=number(rec['round_seconds'])
        agent=number(rec['agent']['duration_seconds'])
        train=number(rec['training_seconds']) if 'training_seconds' in rec else None
        # Invalid submissions can exit before _compare initializes a fit.
        if (train is None and rec.get('pipeline_status')=='INVALID' and
                'adaptation_status' not in rec and 'fit_executed' not in rec and
                not any(k.startswith('candidate/') for k in records)):
            train=0
        residual=total-agent-train if train is not None else None
        if new is not None and residual is not None and new>residual+.1:
            raise ValueError('overlapping stage clocks')
        rows.append(dict(round=i,seconds=total,agent=agent,training=train,detection=new,inference=inference,
                         remainder=residual-(new or 0) if residual is not None else None,
                         charged_detections=len(live),skipped_detections=len(records)-len(live),
                         calls=number(rec['agent']['model_calls']),tools=number(rec['agent']['tool_calls']),
                         tokens=number(rec['agent']['input_tokens'])+number(rec['agent']['output_tokens']),
                         actual_fits=int(bool(rec.get('fit_executed'))),checks=number(rec.get('self_checks',0))))
    def total(column):
        return None if any(r[column] is None for r in rows) else round(sum(r[column] for r in rows),6)
    totals={k:total(k) for k in rows[0] if k!='round'} if rows else {}
    if rows and totals['training'] is not None and totals['detection'] is None:
        totals['remainder']=round(totals['seconds']-totals['agent']-totals['training'],6)
    return dict(key=key,completed_rounds=len(rows),totals=totals,rounds=rows)


def read_one(run):
    from layout import ROOT, read
    path=run.meta/'archive.json'
    if run.fresh and path.is_file():
        data=collect_archived(ROOT/'archives'/(run.key+'.manifest.json'),run.key,read(path))
    else:
        data=collect_live(run.host/'rounds')
    return summarize(run.key,data)


if __name__=='__main__':
    import os
    import sys
    from layout import ALL,Run,now
    os.nice(12)
    targets=[Run.parse(name) for name in sys.argv[1:]] or ALL
    print(json.dumps(dict(at=now(),runs=[d for r in targets if (d:=read_one(r))['completed_rounds']])))
