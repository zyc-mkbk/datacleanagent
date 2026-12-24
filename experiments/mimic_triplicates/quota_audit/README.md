# 两把 MiniMax 密钥的额度核对

这份报告帮助判断长 Val 能否完整运行，以及五小时以外是否还有周额度瓶颈。它只收集额度、时间和请求计数。它读取运行回执中的请求计数、工具时间、额度日志和历史汇总，不使用分数决定顺序。它不分发任务、不调用模型、不读取原始表、不修改正在运行的代码和试次。周余量、窗口余量来自各自的官方剩余额度查询。不要把两项当作两个可累加的余额。

读取实际队列时在服务器批次目录执行。将本目录的 snapshot.py 放在获准的私有目录，下面以 qa/quota_audit/snapshot.py 为例。每次只运行一次。服务器已有配置时无需显示或复制密钥。

```bash
cd ~/datacleanagent_joint/setup/three-runs-20261223
umask 077
PY=../../releases/rgcn-as212-val-progress-31eef904/venv/bin/python
PYTHONPATH="$PWD/app:$PWD/ops_span" DCA_PLAN_GUARD=1 \
  DCA_MODEL_CONFIG="$HOME/datacleanagent_joint/app/model_config.local.yaml" \
  "$PY" -B qa/quota_audit/snapshot.py --collect > qa/quota.json.part && \
  mv qa/quota.json.part qa/quota.json
```

可在本地用 `python -B snapshot.py --render quota.json > quota.md` 渲染汇总。若采集时阶段变化或官方额度查询失败，保留上次成功报告，重新采集即可。需要服务器上已有的 ops_span/ 模块和已登记的任务。没有运行回执的试次不会算为已完成。

## 如何理解报告

- 只对尚未启动的任务求和。通常用量取本组合已知主会话请求数均值向上取整，加一次脚本优化。预留请求遵循现有调度器。后续的历史记录会改变这两个估计。
- 已完成任务用于真实调度。附加模拟将当前不完整的样本也算入最近至多五次观测，按相同规则估计下一次可能采用的消耗率。百分比读数有取整，且其他客户端、不同上下文长度、延迟扣减都会影响它。周容量按各自扣留安全余量后分别向下取整再相加。
- 若单个任务预计超出两把密钥满窗口的合计容量，用历史节奏和三种间隔压缩方式模拟，按一分钟步长计算所有场景的最小峰值。这个峰值超过容量时，按当前参数可能找不到启动时点。它是风险提示，不能用来授权启动。实际派发需要再查余额，核对周容量、资源和冻结记录。
- 对照表只列相邻采样间隔超过十分钟、主会话新增请求不超过四次且未跨短窗口的余额下降。在这期间可能存在其他扣减，无法将变化全部归给本任务。

在本目录用 Conda 环境执行 `conda run -n dataclean python -B -m pytest -q -p no:cacheprovider checks.py` 测试。离线用例不连服务器或模型接口。
