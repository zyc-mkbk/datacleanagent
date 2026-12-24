"""Render a local aggregate from host timing counters only."""
import json
from pathlib import Path
import sys
import math
import csv


def minutes(value):
    return f'{value/60:.1f}' if value is not None else '未记录'


def render(data, dest):
    runs=data['runs']
    if len({x['key'] for x in runs})!=len(runs):
        raise ValueError('duplicate key')
    fields=['seconds','agent','training','detection','inference','remainder']
    lines=['# 验证阶段耗时拆分','',f"北京时间 {data['at'].replace('T',' ')[:19]} 更新。各列以分钟计，包含当时已经写完轮次记录的实验。尚未结束的实验仅累计已完成轮次。",'',
           '| 试次 | 完成轮数 | 轮次合计 | Agent | 图微调 | 图检测 | 其中推理 | 其他 | 真实微调次数 | 复用检测次数 |',
           '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    raw=[]
    for row in runs:
        t=row['totals']
        if not t or row['completed_rounds']!=len(row['rounds']):
            raise ValueError('empty or incomplete cases')
        if t['training'] is not None and abs(sum(t[k] or 0 for k in ['agent','training','detection','remainder'])-t['seconds'])>.1:
            raise ValueError('timing totals do not reconcile')
        values=[row['key'],str(row['completed_rounds'])]+[minutes(t[n]) for n in fields]
        values.extend(str(t[k]) for k in ('actual_fits','skipped_detections'))
        lines.append('|'+'|'.join(values)+'|')
        raw.extend(dict(run=row['key'],**q) for q in row['rounds'])
    lines.extend(['','## 如何读这张表','',
        '- 轮次合计只计已写入 round.json 的验证轮次。它不含排队、轮次之外的准备和冻结、正式 Test、评分归档，以及中断后没有形成完整轮次的耗时。K29 4.7% 首次实验在另一轮中止，因此这里的六轮时间小于主会话全部用时。',
        '- Agent 时间包括模型请求、工具执行和轮内 Train 自检。图微调是宿主记录的训练流程耗时，可能包含准备、装载或复用候选权重的时间。真实微调次数以 fit_executed 为准。ICU5000 1.6% 和 N18 4.7% 的首次运行第 1 轮提交无效，在微调前退出，微调用时计 0。',
        '- 图检测按本轮确实重新运行的 Train、Val 检测合计。进程内命中缓存或持久化命中预测的记录均不重复加时。复用检测次数以各切分的单份检测报告为单位。仅复用建图和向量，仍实际推理的任务计入检测。',
        '- 其中推理是图检测的子项，不能再加到合计里。原串行版本缺少相应计时的场次标为未记录，其检测开销合并到其他。其他还包括规则重放、评分、证据核查、文件读写和未独立计时的缓存处理。',
        '- 轮次以外的优化和正式 Test 用时应分开查看。下方 CSV 保留秒数、已结束轮次的调用和 token 计数。未生成用量的请求无法由本表估算。',
        '', '[逐轮明细](phases.csv) · [已完成试次与均值](progress.md)', ''])
    if not raw:
        raise ValueError('no completed rounds')
    with (dest/'phases.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(raw[0]))
        writer.writeheader()
        writer.writerows(raw)
    (dest/'phases.md').write_text('\n'.join(lines),encoding='utf-8')


if __name__=='__main__':
    path=Path(sys.argv[1]).resolve()
    render(json.loads(path.read_text()),path.parent)
