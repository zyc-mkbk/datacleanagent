"""Trial of chronological witness indexing versus time-only caching, never on Test."""
import asyncio
from pathlib import Path
import tempfile
import json
import os
import statistics

from index import combine
from iso_cache import materialize
from layout import Run, TEMP, need, read, now, capacity
from workflow.graph_replay import tree_sha256
from workflow.graph_optimization import _replay, _tables


async def main():
    run=Run.parse('n18-4p7.r2')
    need(capacity()['disk_gib']>100 and capacity()['ram_gib']>150,'insufficient resources')
    host=run.host
    manifest=read(host/'run_manifest.json')
    winner=read(host/'run_report.json')
    expected=winner['code_sha256']
    source=host/'reproducible_snapshot/pipeline'
    need(winner['status']=='SUCCESS_REPRODUCIBLE' and winner['standalone_identical'] is True,'invalid original')
    splits=('train','validation')
    raw={s:Path(manifest['configuration'][s+'_raw']) for s in splits}

    def confirmed():
        return tree_sha256(source)==expected and all(p.name=='raw' and p.parent.name==s and p.resolve()==p
               and tree_sha256(p)==manifest[s+'_raw_sha256']==run.pins[s+'_raw_sha256'] for s,p in raw.items())

    need(confirmed(),'unbound inputs')
    evidence={s:{k:_tables(host/'final_replay'/s/k) for k in ('repaired','result')} for s in splits}
    t={v:[] for v in ['original','cached','indexed']}
    started=now()
    with tempfile.TemporaryDirectory(dir=TEMP,prefix='witness-') as tmp:
        temp=Path(tmp)
        code=dict(original=source,cached=temp/'cached',indexed=temp/'indexed')
        a=materialize(source,code['cached'],expected)
        b=combine(source,code['indexed'],expected)
        need(len({expected,a,b})==3,'candidate missing')
        for sequence in [('original','cached','indexed'),('indexed','cached'),('cached','indexed')]:
            for version in sequence:
                elapsed=0
                for split in splits:
                    with tempfile.TemporaryDirectory(dir=temp) as out:
                        seconds,hashes=await _replay(code[version],raw[split],Path(out),1200)
                    if version=='original':
                        evidence[split]['reviews']=hashes['reviews']
                    need(hashes==evidence[split],'output changed')
                    elapsed+=seconds
                t[version].append(round(elapsed,4))
                print('verified',version,round(elapsed,2),flush=True)
        need(a==tree_sha256(code['cached']) and b==tree_sha256(code['indexed']) and confirmed(),'changed trial')
    print(json.dumps(dict(key=run.key,verified=True,inputs=list(splits),started=started,finished=now(),times=t,
                          median={k:statistics.median(v) for k,v in t.items()})),flush=True)


if __name__=='__main__':
    os.umask(0o077)
    os.nice(15)
    asyncio.run(main())
