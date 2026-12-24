"""Only synthetic rows. Compare all report fields to the unchanged project scorer."""
import csv
import gzip
from pathlib import Path
import random
import pytest

from workflow import reference_evaluation as reference
from trial.workflow import reference_evaluation as trial

def write(p,header,rows):
    opener=gzip.open if p.suffix=='.gz' else open
    with opener(p,'wt',newline='',encoding='utf-8') as stream:
        w=csv.writer(stream)
        w.writerow(header)
        w.writerows(rows)

def outcome(fn,args):
    try:
        return fn(**args)
    except Exception as exc:
        return type(exc).__name__,str(exc)

def evaluate(folder,monkeypatch,header,other,keys,rows_a,rows_b,disk,compressed=False):
    left=folder/('l.csv.gz' if compressed else 'l.csv')
    right=folder/('r.csv.gz' if compressed else 'r.csv')
    write(left,header,rows_a)
    write(right,other,rows_b)
    args=dict(reference_file=left,result_file=right,relative_path='table.csv',category='equal_weight',weight=1/13,
              fallback_key_column='',key_columns_override=keys)
    for module in (reference,trial):
        monkeypatch.setattr(module,'_use_disk_assisted',lambda a,b:disk)
    r=outcome(reference._compare_file,args)
    c=outcome(trial._compare_file,args)
    assert r==c
    return r

@pytest.mark.parametrize('disk',[False,True])
def test_overlap_and_empty(tmp_path,monkeypatch,disk):
    header=['a','b']
    for x,y in ((0,0),(1,0),(0,1),(1,1),(2,1),(1,3),(4,7)):
        result=evaluate(tmp_path,monkeypatch,header,header,header,[['01','Yes']]*x,[['1.000000',' yes ']]*y,disk)
        assert result['matched_key_rows']==min(x,y)
        assert result['exact_row_matches']==min(x,y)
    score=evaluate(tmp_path,monkeypatch,header,header,['a'],[['1','A']],[['1','wrong']],disk)
    assert score['matched_key_rows']==1 and score['exact_row_matches']==0

@pytest.mark.parametrize('disk',[False,True])
def test_header_and_unicode(tmp_path,monkeypatch,disk):
    left=[['A','x,y'],['B','1 day 00:00:00'],['B','x\n"y"'],['C','1.0000005'],['中文','\0'],['',None],['X','x'*180000]]
    right=[['x,y','a'],['24','B'],['X\n"y"','b'],['1.000001','c'],['\0','中文'],['NaN','null'],['x'*180000,'x']]
    for columns in (['b','a'],['a'],['a','a'],['a','b','extra']):
        for keys in (['a','b'],['b','a'],['a'],['a','a']):
            evaluate(tmp_path,monkeypatch,['a','b'],columns,keys,left,right,disk,True)

@pytest.mark.parametrize('disk',[False,True])
def test_ambiguous_duplicates_and_invalid_rows(tmp_path,monkeypatch,disk):
    header=['x','y','z']
    for rows in ([['x','','1'],['x','1',''],['x','1','1']], [['abc','def','ghi','overflow']], [[]]):
        for keys in (header,['x'],['x','y']):
            evaluate(tmp_path,monkeypatch,header,header,keys,rows,list(reversed(rows)),disk)
    evaluate(tmp_path,monkeypatch,['x','x'],['x','x'],['x'],[['A','B']],[['A','C']],disk)

@pytest.mark.parametrize('disk',[False,True])
def test_random_tables(tmp_path,monkeypatch,disk):
    gen=random.Random(613)
    choices=['','NULL','none','nAt','中文','α','ß','SS','"','\n','a,b','2.0','01.0000001','20:01:01','3','1e6','-0.0','0','1','NaN','∞']
    for i in range(120):
        n=gen.randint(1,8)
        header=[f'x{j}' for j in range(n)]
        keys=header[:] if i%3 else header[:gen.randint(1,n)]
        gen.shuffle(keys)
        pool=[[gen.choice(choices) for _ in header] for _ in range(gen.randint(1,17))]
        left=gen.choices(pool,k=gen.randint(0,23))
        right=gen.choices(pool,k=gen.randint(0,23))
        evaluate(tmp_path,monkeypatch,header,header,keys,left,right,disk)

