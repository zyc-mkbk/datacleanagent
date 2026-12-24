"""A disposable large CSV test, using synthetic rows and the actual disk threshold."""
import csv
import json
import os
import tempfile
import time
from pathlib import Path
from workflow import reference_evaluation as original
from trial.workflow import reference_evaluation as trial

def create(folder):
    headers=['entity','visit','at','item','reading','units','label']
    pair=[]
    size=720000
    for side in (0,1):
        p=folder/('right.csv' if side else 'left.csv')
        pair.append(p)
        with p.open('w',newline='') as stream:
            writer=csv.writer(stream)
            writer.writerow(headers)
            for j in range(size):
                i=j if j%157 else max(j-1,0)
                writer.writerow([i//5,i//2,'2026-01-01 09:%02d:00'%(i%60),i%30,
                                 ('3.5000' if side else '3.5') if not (side and i%31==0) else '4.0',
                                 'units', 'mock_quote_", '+str(i%120)+' '+'sample '*8])
    return headers,pair,size

if __name__=='__main__':
    os.umask(0o077)
    with tempfile.TemporaryDirectory(prefix='scorer-parity-') as work:
        columns,pair,n=create(Path(work))
        assert original._use_disk_assisted(*pair)
        timings=[]
        reports=[]
        for module in (original,trial):
            start=time.perf_counter()
            reports.append(module._compare_file(
                reference_file=pair[0],result_file=pair[1],relative_path='synthetic.csv',category='equal_weight',
                weight=1.0,fallback_key_column='',key_columns_override=columns[::-1]))
            timings.append(round(time.perf_counter()-start,4))
        assert reports[0]==reports[1] and 0<reports[0]['exact_row_matches']<n
        print(json.dumps(dict(rows_each=n,bytes=sum(p.stat().st_size for p in pair),seconds=timings,
                         speedup=round(timings[0]/timings[1],3),report_match=True)))

