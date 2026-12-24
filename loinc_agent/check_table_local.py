"""Exercise all 30 live table projections from sandboxed scripts, offline. No Agent decision is made."""

import argparse
import asyncio
import json
import os
from pathlib import Path

from lab_table import LabTable
from local_context_check import offline
from report import read, verify, write
from script_workspace import ScriptWorkspace


SCRIPT = """import json
from local_tables import read_csv
views = {key: read_csv(key) for key in ('labs.csv','d_labitems.csv','co_tests.csv')}
assert all(set(r) == {'valueuom'} for r in views['labs.csv'])
assert sum(r['target'] for r in views['d_labitems.csv']) == 1
assert all(set(r) == {'label','fluid','category'} for r in views['co_tests.csv'])
for forbidden in ('../labs.csv','reference.csv','valuenum','subject_id','hadm_id','charttime'):
    try:
        read_csv(forbidden)
    except RuntimeError:
        continue
    raise AssertionError('unexpected view')
print(json.dumps(views))
"""


async def run(local, output):
    verify(local)
    data = LabTable.k29()
    if read(local / "protocol.json")["source"] != data.source:
        raise ValueError("输入与离线验证不一致")
    gate = asyncio.Semaphore(3)

    async def check(info):
        async with gate:
            key = info["item"]
            ws = ScriptWorkspace(None, data.project(key), {}, table=data)
            assert list(ws.inputs) == ["/work/item.json"]
            await ws.write_file("/work/query.py", SCRIPT.encode())
            result = await ws.exec_shell(["/bin/sh", "-c", "python query.py"])
            if result.exit_code:
                raise RuntimeError("沙箱读表检查未完成，退出码 " + str(result.exit_code))
            views = json.loads(result.stdout)
            assert views == ws.views and not ws.requests
            assert [r["label"] for r in views["co_tests.csv"]] == info["common_test_names"]
            return dict(key=key, script=ws.runs[0]["sha256"], exit_code=result.exit_code,
                        table_reads=ws.table_reads, forbidden_views_blocked=6)

    rows = await asyncio.gather(*(check(row) for row in read(local / "audit.json")))
    assert {r["key"] for r in rows} == set(data.pilot)
    data.verify_sources()
    summary = dict(mode="offline fixed script, no model, no reference", items=len(rows),
                   approved_views=sum(len(r["table_reads"]) for r in rows),
                   negative_checks=sum(r["forbidden_views_blocked"] for r in rows), network_requests=0)
    if output.exists():
        raise ValueError("保留已有核验记录，请使用新文件名。")
    write(output, dict(summary=summary, runs=rows))
    print(summary)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("local", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    offline()
    asyncio.run(run(args.local, args.output))
