"""Reproduce a speed trial in an isolated directory, with Train and Val raw only."""
from __future__ import annotations

import asyncio
from pathlib import Path
import tempfile
import json
import os
import time
import statistics
from iso_cache import materialize
from layout import Run, TEMP, need, read, capacity, now
from workflow.graph_replay import tree_sha256
from workflow.graph_optimization import _replay, _tables


async def main():
    run=Run.parse('n18-4p7.r2')
    need(capacity()['disk_gib']>100 and capacity()['ram_gib']>150,'insufficient resources')
    host=run.host
    manifest=read(host/'run_manifest.json')
    winner=read(host/'run_report.json')
    original=winner['code_sha256']
    src=host/'reproducible_snapshot/pipeline'
    need(winner['status']=='SUCCESS_REPRODUCIBLE' and winner['standalone_identical'] is True,'invalid original')
    need(tree_sha256(src)==original,'unbound pipeline')
    splits=('train','validation')
    raw={s:Path(manifest['configuration'][s+'_raw']) for s in splits}
    def confirmed():
        return all(p.name=='raw' and p.parent.name==s and p.resolve()==p and
                   tree_sha256(p)==manifest[s+'_raw_sha256']==run.pins[s+'_raw_sha256'] for s,p in raw.items())
    need(confirmed(),'unbound split')
    expected={s:{k:_tables(host/'final_replay'/s/k) for k in ('repaired','result')} for s in splits}
    measurements={s:{k:[] for k in ('original','candidate')} for s in splits}
    started=now()
    with tempfile.TemporaryDirectory(dir=TEMP,prefix='train-val-bench-') as tmp:
        scratch=Path(tmp)
        trial=scratch/'candidate'
        new=materialize(src,trial,original)
        need(new!=original,'unchanged candidate')
        versions={'original':src,'candidate':trial}
        for n in range(3):
            for k in (list(versions) if n%2==0 else list(reversed(versions))):
                for split in splits:
                    with tempfile.TemporaryDirectory(dir=scratch) as out:
                        elapsed,hashes=await _replay(versions[k],raw[split],Path(out),1200)
                    if n==0 and k=='original':
                        expected[split]['reviews']=hashes['reviews']
                    need(hashes==expected[split],'repaired tables, reviews or results changed')
                    measurements[split][k].append(round(elapsed,4))
                    print('verified',n+1,k,split,round(elapsed,2),flush=True)
        need(tree_sha256(src)==original and tree_sha256(trial)==new and confirmed(),'changed benchmark')
    totals={k:[round(sum(measurements[s][k][i] for s in splits),4) for i in range(3)] for k in versions}
    print(json.dumps(dict(key=run.key,started_at=started,finished_at=now(),trial_seconds=measurements,
                         total_seconds=totals,median_speedup=round(statistics.median(totals['original'])/
                         statistics.median(totals['candidate']),4),matched_files=True,matched_reviews=True,
                         standalone_only=True,inputs=list(splits)),sort_keys=True),flush=True)


if __name__=='__main__':
    os.umask(0o077)
    os.nice(15)
    asyncio.run(main())
