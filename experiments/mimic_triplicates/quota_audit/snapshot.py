"""Read-only audit of a finite batch. No model calls, task dispatch or score-based prioritization."""
import json
import math
from pathlib import Path
import sys
import time
from datetime import datetime, timedelta, timezone

ZONE = timezone(timedelta(hours=8))


def stamp(t):
    return datetime.fromtimestamp(t, ZONE).strftime('%m-%d %H:%M')


def recent_cost(history):
    # Mirrors budgeting.learned with an optional in-progress sample substituted as the most recent record.
    ans = {}
    for axis, base, minimum in (('window', .15, .055), ('week', .020, .004)):
        calls = sum(x[axis]['calls'] for x in history[-5:])
        used = sum(x[axis]['drain'] for x in history[-5:])
        if min(calls, used) < 0 or not math.isfinite(calls + used):
            raise ValueError('invalid cost history')
        ans[axis] = base if calls < 150 else max(minimum, round(1.15*(used+base*150)/(calls+150), 5))
    return ans


def sparse(samples):
    """Long gaps with few new requests. Counters do NOT identify who spent quota."""
    found = []
    for a,b in zip(samples, samples[1:]):
        dt = b['at'] - a['at']
        count = b['issued'] - a['issued']
        if dt <= 600 or not 0 <= count <= 4:
            continue
        left, right = ({p['slot']: p for p in v['rows']} for v in (a,b))
        if set(left)!=set(right) or set(left)!={1,2}:
            continue
        if any(left[j]['window_end']!=right[j]['window_end'] for j in left):
            continue
        drops = [left[j]['window']-right[j]['window'] for j in (1,2)]
        if min(drops)<0 or sum(drops)<=0:
            continue
        found.append(dict(start=a['at'],end=b['at'],calls=count,drops=drops))
    return found


def weekly_capacity(rows, cost, reserve):
    if (not math.isfinite(cost) or cost<=0 or not 0<=reserve<100 or sorted(r['slot'] for r in rows)!=[1,2]
            or not all(0<=r['week']<=100 for r in rows)):
        raise ValueError('invalid accounts or rate')
    return [max(0,math.floor((r['week']-reserve)/cost)) for r in sorted(rows,key=lambda item:item['slot'])]


def peak_envelope(traces, projected, profiles, demand):
    # In each minute before a reset, take the maximum load across every scenario and window.
    scenarios = [p for t in traces for p in profiles(t)]
    if not scenarios or any(not p for p in scenarios) or projected<=0:
        raise ValueError('no valid timing curve')
    best, minutes = min((max(max(demand(p,projected,60*m)) for p in scenarios),m) for m in range(6,301))
    return dict(min_peak=best, offset_minutes=minutes)


def snapshot():
    import budgeting
    from layout import BATCH, Run, ROOT, read, optional
    from window_plan import profiles, demand, timing
    from plan_budget import WEEK_RESERVE, WINDOW_RESERVE
    q=read(ROOT/'queue.json')
    states=q['states']
    history=[]
    working=[]
    ranges=[]
    for run in BATCH:
        if not run.fresh:
            continue
        status=states[run.key]['val']
        record=run.meta/'val.cost.json'
        if record.is_file():
            history.append((record.stat().st_mtime_ns,read(record)))
            samples=read(run.meta/'val.quota.json')
        elif status=='active':
            samples=budgeting.samples(run.host/'worker.log')
            working.append(dict(key=run.key,observed_calls=samples[-1]['issued'] if samples else 0,
                                sampled_at=samples[-1]['at'] if samples else None, cost=budgeting.costs(samples)))
        else:
            continue
        ranges.extend(dict(key=run.key,**v) for v in sparse(samples))
    if len(working)>1:
        raise ValueError('multiple active validations')
    recent=[cost for _,cost in sorted(history)]
    if recent_cost(recent)!=budgeting.learned():
        raise ValueError('quota model changed during audit')
    mixed=recent_cost(recent+[s['cost'] for s in working if s['observed_calls']>0])
    rows=budgeting.live()
    ts=time.time()
    if len(rows)!=2 or any('error' in x or type(x.get('slot')) is not int for x in rows):
        raise RuntimeError('could not read both accounts')
    if sorted(x['slot'] for x in rows)!=[1,2] or any(
            not x['at']-10 <= ts < min(x['week_end'], x['window_end'], x['at']+90) for x in rows):
        raise RuntimeError('no reliable pair of quota readings')
    slots=[{k:x[k] for k in ('slot','week','week_end','window','window_end','at')} for x in sorted(rows,key=lambda v:v['slot'])]
    if any(type(v) not in (int,float) or not math.isfinite(v) for row in slots for v in row.values()):
        raise ValueError('unexpected quota data')
    full=2*math.floor((100-WINDOW_RESERVE)/mixed['window'])
    waiting=[]
    for r in BATCH:
        if not r.fresh or states[r.key]['val']!='pending':
            continue
        prior=read(Run(r.profile,1).meta/'result.json')['model_calls']
        prev=Run(r.profile,2)
        seen=(optional(prev.meta/'val.usage.json') or optional(prev.meta/'result.json')).get('model_calls')
        observed=[prior,seen] if r.rep==3 and seen else [prior]
        projected=budgeting.expected(r)
        info=dict(key=r.key,previous=len(observed),typical=math.ceil(sum(observed)/len(observed))+1,
                  forecast=projected,ready_source=r.rep==2 or states[prev.key]['test']=='done')
        if projected>full:
            traces=[timing(Run(r.profile,j)) for j in range(1,len(observed)+1)]
            info.update(peak_envelope(traces, projected, profiles, demand))
        waiting.append(info)
    # Never suggest starting something if the available states changed during data collection.
    last=read(ROOT/'queue.json')
    if last['states']!=states or last['held']!=q['held'] or last['blocked']!=q['blocked']:
        raise RuntimeError('active stages changed, retry the snapshot')
    return dict(at=datetime.fromtimestamp(ts, ZONE).isoformat(timespec='seconds'),live=slots,week_capacity=weekly_capacity(slots,mixed['week'],WEEK_RESERVE),
                standard=recent_cost(recent),simulated=mixed,full_window=full,weekly_reserve=WEEK_RESERVE,
                window_reserve=WINDOW_RESERVE,paid_history_n=len(recent),active=working,pending=waiting,
                sparse=ranges,blocked=len(q['blocked']),held=q['held'],
                stale=ts-datetime.fromisoformat(q['at']).timestamp()>240 and not (ROOT/'complete.json').exists())


def as_text(d):
    rows=d['pending']
    if len({r['key'] for r in rows})!=len(rows):
        raise ValueError('duplicate pending run')
    total=sum(r['typical'] for r in rows)
    buffered=sum(r['forecast'] for r in rows)
    safe=sum(d['week_capacity'])
    s=d['simulated']
    head=["# MiniMax 额度和待运行任务", '',f"北京时间 {d['at'][:19].replace('T',' ')}。只读快照，不会触发排队、模型调用或重放。",'']
    if d['held'] or d['stale'] or d['blocked']:
        head.extend([f"调度状态需复核。新任务暂停 {d['held']}，心跳超时 {d['stale']}，需检查的阶段数 {d['blocked']}。",''])
    head.extend(['|密钥|五小时余额|本次窗口结束|周余额|本周结束|保留安全余量后估计周请求数|',
                 '|---|---:|---|---:|---|---:|'])
    for q,cap in zip(d['live'],d['week_capacity']):
        head.append(f"|{q['slot']}|{q['window']:g}%|{stamp(q['window_end'])}|{q['week']:g}%|{stamp(q['week_end'])}|{cap:,}|")
    head+=['',f"保留每把密钥 {d['window_reserve']} 个窗口百分点和 {d['weekly_reserve']} 个周百分点。按近期样本，单次调用估算消耗 {s['window']:.5f} 个窗口百分点和 {s['week']:.5f} 个周百分点。两把密钥均为满窗口时，合计估算可发 {d['full_window']:,} 次请求，周余额仍需单独满足。",'']
    for a in d['active']:
        head.append(f"当前 {a['key']} 最近采样累计约 {a['observed_calls']:,} 次请求。下方需求不包含当前 Val 未完成的部分。")
    head+=['',f"尚未开始的 {len(rows)} 次 Val，按同组合历史均值估计约 {total:,} 次请求，各次按调度预留合计 {buffered:,} 次。当前两把密钥的周余量估计支持约 {safe:,} 次。"]
    if not rows and not d['active']:
        head.append('没有尚待启动的 Val。是否完成全部测试和归档请核对成绩与归档表。')
    elif total>safe:
        head.append('按这次估计，全部剩余任务可能需要等到下周。每五小时刷新只恢复短窗口，实际用量和其他会话的扣减将影响结果。')
    elif buffered>safe:
        head.append('当前估计可覆盖常见用量，若都接近预留量仍可能需要跨周。')
    head+=['','|试次|可用历史次数|历史均值加优化请求|开跑预留请求|第二次 Test 前置条件|五小时窗口估计|',
          '|---|---:|---:|---:|---|---|']
    for r in rows:
        mode='满窗口可覆盖' if r['forecast']<=d['full_window'] else (
             f"最小模拟峰值 {r['min_peak']} 仍超量" if r['min_peak']>d['full_window'] else f"需跨刷新，最小模拟峰值 {r['min_peak']}")
        src='已满足' if r['ready_source'] else '尚未满足'
        if r['key'].endswith('.r2'):src='无此要求'
        head.append(f"|{r['key']}|{r['previous']}|{r['typical']}|{r['forecast']}|{src}|{mode}|")
    head+=['','时间分布按历史和三种缩短长间隔的情景估算，刷新点两侧各留五分钟误差。对超过满窗口容量的任务，按一分钟粒度扫描全部模拟启动点。周量不足、余额未满或两把密钥刷新错开都可能减少实际选择。估算不会改变正在执行的方案。','',
           '## 两次采样之间请求很少的时段','']
    gaps=d['sparse']
    if gaps:
        head+=['|试次|起止时间|请求增量|密钥 1 余额下降（百分点）|密钥 2 余额下降（百分点）|','|---|---|---:|---:|---:|']
        for v in gaps:
            head.append(f"|{v['key']}|{stamp(v['start'])} 至 {stamp(v['end'])}|{v['calls']}|{v['drops'][0]:g}|{v['drops'][1]:g}|")
    else:
        head.append('暂无符合条件的采样间隔。')
    head+=['','相邻样本间隔超过 10 分钟，主会话累计请求增加 0 至 4 次，且两把密钥均未跨刷新点。只列五小时余额有下降且无回升的间隔。无法从这些数据区分延迟记账、其他客户端或本任务各自消耗。调度学习时跳过超过 10 分钟的间隔。','',
           f"已完成并有额度样本的 Val 共 {d['paid_history_n']} 次。上表按最近至多五次估计，包含仍在运行的部分样本。实际调度只用完整记录，当前每次请求按窗口 {d['standard']['window']:.5f}、周 {d['standard']['week']:.5f} 个百分点估算。新实验开始前重新查询。后续试次的预留量将按新历史更新。",'',
           '[运行结果](progress.md) · [阶段耗时](phases.md) · [完整归档](archives.md)','']
    return '\n'.join(head)


if __name__=='__main__':
    if sys.argv[1:]==['--collect']:
        print(json.dumps(snapshot(),allow_nan=False))
    elif len(sys.argv)==3 and sys.argv[1]=='--render':
        print(as_text(json.loads(Path(sys.argv[2]).read_bytes())),end='')
    else:
        raise SystemExit('expected --collect or --render <aggregate.json>')
