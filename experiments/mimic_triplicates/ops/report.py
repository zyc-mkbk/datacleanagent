"""Reconcile matched Val/Test receipts. Export aggregate-only CSV, Markdown and JSON."""
import csv
import io
import json
import math
import os
from pathlib import Path
import statistics
from datetime import datetime
from layout import (ALL, BATCH, PROFILES, Run, ROOT, BASE, JOB, ENTERED, now, need, digest,
                    read, optional, save, private, shaobj)
import budgeting

FLAGS={'k29-1p6.r1':'历史 exp07。Val 当时使用旧反馈，Val、Test 的 final 为留存证据事后重算。',
       'k29-4p7.r1':'历史 Val 中断后，恢复第 5 轮并复核通过。仅计已冻结的正式 Test。',
       'n18-1p6.r1':'历史首次 Test 人为中止且无分，计入等价性验证后的唯一有分结果。',
       'icu5000-4p7.r1':'历史首次 Test 人为中止且无分，计入等价性验证后的唯一有分结果。',
       ENTERED:'批次前已启动的第 2 次 Val，使用原版本。事后核实无可安全改写的优化点。'}
METRICS=['val_score','replay_score','test_score']+[s+'_'+kind+'_'+metric for s in ('val','test')
          for kind in ('detection','repair') for metric in ('precision','recall','f1')]
EFF=['model_calls','tool_calls','total_tokens','duration_seconds','test_replay_seconds','test_score_seconds']

def metric_values(obj,split):
    need(obj['status']=='PASS' and obj['caliber']=='final' and obj['split']==('validation' if split=='val' else 'test'),
         'inconsistent final metric')
    values={}
    for mode in ('detection','repair'):
        g=obj['groups']['all'][mode]
        for k in ('precision','recall','f1'):
            value=g[k]
            need(type(value) in (float,int) and math.isfinite(value) and 0<=value<=1,'invalid metric')
            values[f'{split}_{mode}_{k}']=value
    return values

def capture(run):
    src=run.host
    te=run.test/'host'
    val=src if run.key!='k29-4p7.r1' else run.exp/'best_recovery/val/host'
    w=read(val/'run_report.json')
    source=read(src/'run_manifest.json')
    m=read(te/'run_manifest.json')
    report=read(te/'run_report.json')
    prior=read(Path(m['validation_experiment'])/'host/run_manifest.json')
    identity=prior['source_graph_val']
    pins=run.pins
    roundno=w['selected_code_round']
    need(report['status']=='SUCCESS' and report['scored'] is True and report['test_execution_count']==1
         and report['replay_status']=='SUCCESS' and report['frozen_snapshot_sha256']==m['frozen_snapshot_sha256']
         ==read(te/'test_started.json')['frozen_snapshot_sha256'] and 0<=report['score']<=1,'Test not complete')
    need(w['status']=='SUCCESS_REPRODUCIBLE' and w['best_score']==w['reproducible_score']
         and w['code_sha256']==identity['code_sha256'] and w['model_sha256']==identity['model_sha256']
         and roundno==prior['source_code_round'] and prior['no_graph_prediction'] is True
         and prior['model_at_execution'] is None and Path(identity['validation_experiment'])==val.parent,
         'Val / Test identity mismatch')
    need(source['prompt_sha256']==pins['prompt_sha256'] and source['skills']==pins['source_skills']
         and source['initial_model_sha256']==pins['initial_model_sha256']
         and m['evaluation_manifest_sha256']==pins['evaluation_sha256']
         and source['configuration']['benchmark_profile']==run.profile
         and Path(m['test_raw'])==Path(source['configuration']['train_raw']).parents[1]/'test/raw',
         'experiment settings mismatch')
    need(source['configuration']['seed']==666,'unexpected seed')
    if run.rep>1:
        need(read(run.meta/'test.success.json')['test']==digest(te/'run_report.json')
             and read(run.meta/'launch.json')['test_inputs_sha256']==shaobj(pins['test']),'unbound Test')
    vpath=src/'rounds'/('round_%04d'%roundno)/'feedback_cell_metrics.json'
    ref=read(vpath)
    tpath=te/'error_metrics/final.json'
    if run.key=='k29-1p6.r1':
        vpath=ROOT/'legacy/k29-1p6-exp07-val-round2-final.json'
        tpath=ROOT/'legacy/k29-1p6-exp07-final.json'
    v=read(vpath)
    t=read(tpath)
    need(v['evidence_sha256']==ref['evidence_sha256'] and t['evidence_sha256']==digest(te/'test_result_package/script_reviews.zip'),
         'wrong review evidence')
    for s,metrics in [('val',v),('test',t)]:
        need(metrics['native_log_sha256']==next(v for k,v in pins[s].items() if k.endswith('/mimic_native_error_log.csv')),
             'wrong native ledger')
    u=budgeting.usage(run)
    opt=w.get('script_optimization',{})
    opt_status=opt.get('status') or ('ADOPTED' if prior['mode']=='independent_postval_script' else 'ORIGINAL')
    row=dict(key=run.key,profile=run.profile,rep=run.rep,score_definition='final',val_score=w['best_score'],
             replay_score=w['reproducible_score'],test_score=report['score'],best_round=roundno,
             rounds=w.get('rounds',read(src/'run_report.json').get('rounds')),
             test_replay_seconds=report['replay_duration_seconds'],test_score_seconds=report['scoring_duration_seconds'],
             optimization=opt_status,optimizer_calls=opt.get('model_turns'),seed=source['configuration']['seed'],
             script_sha256=report['frozen_snapshot_sha256'],val_report_sha256=digest(val/'run_report.json'),
             test_report_sha256=digest(te/'run_report.json'),val_final_sha256=digest(vpath),test_final_sha256=digest(tpath),
             prompt_sha256=source['prompt_sha256'],val_source=str(val.relative_to(BASE)),test_source=str(te.relative_to(BASE)),
             note=FLAGS.get(run.key,''),**metric_values(v,'val'),**metric_values(t,'test'),**u)
    return row

def ensure(run):
    dest=run.meta/'result.json'
    if not dest.is_file():
        private(run.meta)
        save(dest,capture(run))
    result=read(dest)
    need(result['key']==run.key and result['rep']==run.rep and result['profile']==run.profile,'unexpected result')
    return result

def aggregate(rows):
    need(len(rows)==len(set(r['key'] for r in rows)) and
         len(rows)==len({r['test_source'] for r in rows})==len({r['val_source'] for r in rows}),
         'duplicate run or test')
    result=[]
    for profile in PROFILES:
        cases=sorted([r for r in rows if r['profile']==profile],key=lambda r:r['rep'])
        reps=[x['rep'] for x in cases]
        need(len(reps)==len(set(reps)) and set(reps)<={1,2,3},'unexpected replicate')
        group=dict(profile=profile,n=len(cases),reps=reps,complete=reps==[1,2,3])
        for metric in METRICS+EFF:
            values=[r[metric] for r in cases] if group['complete'] else []
            group[metric+'_mean']=statistics.fmean(values) if values else None
            group[metric+'_sd']=statistics.stdev(values) if values else None
        result.append(group)
    return result

def textfile(dest,text):
    tmp=dest.with_name('.'+dest.name+str(os.getpid()))
    with tmp.open('w',encoding='utf-8',newline='') as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp,dest)

def table(dest,rows):
    if not rows:
        return
    stream=io.StringIO()
    w=csv.DictWriter(stream,fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
    textfile(dest,'\ufeff'+stream.getvalue())

def export():
    rows=[]
    for r in ALL:
        if r.rep==1 or (r.meta/'test.success.json').exists():
            rows.append(ensure(r))
    summary=ROOT/'summary'
    private(summary)
    groups=aggregate(rows)
    data=dict(at=now(),completed=len(rows),target=24,complete_groups=sum(s['complete'] for s in groups),groups=groups,results=rows)
    table(summary/'runs.csv',rows)
    table(summary/'means.csv',groups)
    lines=['# 八组 MIMIC 重复实验','',f"更新于 {data['at']}，已有 {len(rows)} / 24 份正式成绩。{data['complete_groups']} 组可计算三次均值。",'',
           '每个组合包含三次独立 Val 和分别绑定的 Test。保留全部已登记结果，包括分数偏低的试次。相同种子、提示词和初始权重下重跑，衡量的是流程重复性。历史运行与新版本存在差异，见下方备注。','',
           '|组合|已完成|第 1 次 Test|第 2 次 Test|第 3 次 Test|Test 均值 ± 样本标准差|检测 F1 均值|修复 F1 均值|',
           '|---|---:|---:|---:|---:|---:|---:|---:|']
    for s in groups:
        scores={r['rep']:r['test_score'] for r in rows if r['profile']==s['profile']}
        values=[f'{scores[i]:.6f}' if i in scores else '待完成' for i in (1,2,3)]
        avg=[f"{s['test_score_mean']:.6f} ± {s['test_score_sd']:.6f}",f"{s['test_detection_f1_mean']:.6f}",f"{s['test_repair_f1_mean']:.6f}"] if s['complete'] else ['—']*3
        lines.append('|'+ '|'.join([s['profile'],str(s['n'])+'/3',*values,*avg])+'|')
    lines+=['','## 每次运行','',
       '|运行|最佳轮|Val 综合分|Test 综合分|Test 检测 F1|Test 修复 F1|模型请求|工具调用|总 token|Agent 分钟|Test 重放分钟|',
       '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        lines.append(f"|{r['key']}|{r['best_round']}|{r['val_score']:.6f}|{r['test_score']:.6f}|{r['test_detection_f1']:.6f}|{r['test_repair_f1']:.6f}|{r['model_calls']}|{r['tool_calls']}|{r['total_tokens']:,}|{r['duration_seconds']/60:.1f}|{r['test_replay_seconds']/60:.1f}|")
    lines+=['','## 口径与例外','',
       '检测、修复使用 final。每次先独立计算，再对三份结果等权平均。各项 P、R、F1 以及样本标准差保存在 means.csv。Agent 用时、调用和 token 采用主会话各轮之和，脚本优化调用另列。Test 重放用时不含评分与归档。','']
    lines.extend(f"- {r['key']}　{r['note']}" for r in rows if r['note'])
    textfile(summary/'progress.md','\n'.join(lines)+'\n')
    save(summary/'progress.json',data,replace=True)
    return data

if __name__=='__main__':
    os.umask(0o077)
    result=export()
    print(now(),result['completed'],result['complete_groups'])

