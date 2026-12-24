"""Read-only view of a running batch, without accessing model configuration."""
import argparse
import json
import os
from datetime import datetime
from pathlib import Path

from layout import BATCH, ROOT, JOB, Run, CST, optional, read, now, capacity
from budgeting import samples

def read_public(run, stage):
    if stage=='test':
        tag=optional(run.meta/'test.json')
        names={'VERIFYING_WINNER':'核对最佳轮','PREPARING':'准备冻结脚本','VERIFY_TRAIN':'重放 Train',
               'VERIFY_VALIDATION':'重放 Val','PREFLIGHT':'测试预检','VERIFYING_TEST_INPUTS':'校验测试输入',
               'WAIT_CAPACITY':'等待资源','TEST_RUNNING':'离线脚本重放','SCORING_FINAL':'计算 final 指标'}
        status=names.get(tag.get('stage'),tag.get('stage','准备'))
        out=run.test/'host'
        if status=='离线脚本重放' and (out/'test_result_package').is_dir():
            status='结果包已生成，等待综合评分'
        return dict(step=status,since=tag.get('at'))
    if stage=='archive':
        return dict(step='无损压缩与逐文件复核')
    tag=optional(run.meta/'val.json')
    item=dict(step=tag.get('stage'),since=tag.get('at'))
    host=run.host
    try:
        report=optional(host/'run_report.json')
        item['round']=len(list((host/'rounds').glob('round_*')))
        item['closed']=len(list((host/'rounds').glob('round_*/round.json')))
        selection=optional(host/'selection.json')
        selected=[row for row in selection.get('combinations',[]) if row['best']]
        if len(selected)==1:
            best=selected[0]
            item.update(best_round=best['round'],val=best['score'])
            feedback=optional(host/'rounds'/('round_%04d'%best['round'])/'feedback_cell_metrics.json')
            if feedback.get('caliber')=='final' and feedback.get('status')=='PASS':
                item.update({k+'_f1':feedback['groups']['all'][k]['f1'] for k in ('detection','repair')})
        if report.get('status')=='SUCCESS_REPRODUCIBLE':
            item['step']='冻结完成，正在诊断或检查脚本性能'
        events=samples(host/'worker.log')
        if events:
            last=events[-1]
            item['quota_at']=datetime.fromtimestamp(last['at'],CST).isoformat(timespec='seconds')
            item['model_requests_at_sample']=last['issued']
            item['quota']=[{k:row[k] for k in ('slot','window','week','window_end','week_end')} for row in last['rows']]
        if (host/'worker.log').is_file():
            item['activity_at']=datetime.fromtimestamp((host/'worker.log').stat().st_mtime,CST).isoformat(timespec='seconds')
        if item['round']>item['closed']:
            current=host/'rounds'/('round_%04d'%item['round'])
            step='Agent 分析或编写脚本'
            for file,name in [('self_checks','Agent 自检或修改脚本'),('train_score.json','验证脚本'),
                              ('val_score.json','核对判断依据'),('adapted_model','微调或评估图模型'),
                              ('candidate','同一脚本对照新旧图权重'),('feedback_cell_metrics.json','生成本轮反馈')]:
                if (current/file).exists():
                    step=name
            item['step']=step
    except (OSError,KeyError,TypeError,ValueError):
        item['reading']='文件正在更新，下次查询重读'
    return item

def overview():
    state=read(ROOT/'queue.json')
    summary=read(ROOT/'summary/progress.json')
    stamp=datetime.fromisoformat(state['at'])
    delay=(datetime.now(CST)-stamp).total_seconds()
    active={}
    for key,st in state['states'].items():
        for phase,flag in st.items():
            if flag=='active':
                active[key]={'phase':phase,**read_public(Run.parse(key),phase)}
    counts={s['profile']:s['n'] for s in summary['groups']}
    return dict(checked=now(),heartbeat=state['at'],stale=delay>240 and not (ROOT/'complete.json').exists(),
                completed=summary['completed'],target=summary['target'],complete_groups=summary['complete_groups'],
                archived=sum((r.meta/'archive.json').is_file() for r in BATCH),by_profile=counts,
                active=active,held=state['held'],blocked=state['blocked'],issues=state['issues'],**capacity())

if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--json',action='store_true')
    args=cli.parse_args()
    report=overview()
    if args.json:
        print(json.dumps(report,ensure_ascii=False,indent=2))
    else:
        print(f"北京时间 {report['checked']}   心跳 {report['heartbeat']}")
        print(f"已出分 {report['completed']} / {report['target']}，满三次 {report['complete_groups']} 组，新归档 {report['archived']} 份")
        print('   '.join(f'{key} {n}/3' for key,n in report['by_profile'].items()))
        for run,info in report['active'].items():
            print(run,info['phase'],info['step'])
            if 'round' in info:
                print(f"  当前第 {info['round']} 轮，已完成 {info['closed']} 轮")
            if 'best_round' in info:
                print(f"  最佳第 {info['best_round']} 轮，Val {info['val']:.6f}")
            if 'quota' in info:
                print(f"  额度快照 {info['quota_at']}，当时累计请求约 {info['model_requests_at_sample']} 次")
                for q in info['quota']:
                    print(f"  密钥 {q['slot']}  5 小时剩 {q['window']:g}%  周剩 {q['week']:g}%  "
                          f"窗口结束 {datetime.fromtimestamp(q['window_end'],CST):%m-%d %H:%M}")
        print(f"盘可用 {report['disk_gib']} GiB，内存可用 {report['ram_gib']} GiB")
        if report['stale']: print('调度心跳超过 4 分钟，需复查进程')
        if report['held']: print('已暂停启动新任务')
        if report['blocked'] or report['issues']: print('需核对',report['blocked'],report['issues'])

