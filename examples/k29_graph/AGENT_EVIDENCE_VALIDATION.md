# Agent 判定与图微调验收记录

2026 年 12 月 14 日，K29 1.6% 的 [双向学习方案](K29图检测与Agent双向学习改进方案.md) 在独立项目 `datacleanagent` 的 `feature/rgcn-adaptive-v2` 上实施。代码基线为 `e0d9d61`，本次更新在工作区中。服务器使用经过 SHA-256 核对的源码副本，未覆盖 `exp03`。以下内容只包含汇总数据。

## 代码与合成数据

| 环境 | 实测结果 | 范围 |
| --- | --- | --- |
| macOS，Python 3.11，独立虚拟环境，AgentScope 2.0.4.post1，PyTorch 2.15.0 | 571 通过，2 跳过，0 失败 | 全项目。跳过项是两项 Linux 沙箱测试 |
| Linux，GPU 7，PyTorch 2.6.0+cu124 | 136 通过，0 失败 | 图相关测试，包括 Linux 沙箱、CUDA 合成训练和重放。与本机测试有重叠 |

本机先用独立源码副本验证。最初混用两套 OpenMP 运行库失败，使用独立虚拟环境后通过。macOS 端到端测试需要允许子进程启动系统沙箱。安装对应依赖、进入项目根目录后可用以下命令复查。

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export DCA_LIVE_SANDBOX_TEST=1
python -m pytest -q -rs --tb=short tests
# Linux 选好空闲 GPU 后可选用 CUDA
DCA_SYNTHETIC_DEVICE=cuda python -m pytest -q -rs --tb=short tests/test_graph_*.py
```

### 12 表合成实验

测试程序生成微型模型、虚构数据和脚本化提交，实际运行优化器。该场景特意让来源不报警，便于稳定验证两次不同证据的训练。双报警、循环依赖、冲突与按来源撤回由 [逐格证据测试](../../tests/test_graph_traces.py) 覆盖。真实实验沿用初始模型自身的阈值。

| 轮次 | 原值错误 | 原值正确 | 修后正确 | 优化步数 | 候选权重摘要前 12 位 | 选择 |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| 1 | 2 | 2 | 1 | 2 | `03c1f3c8a806` | 维持原权重 |
| 2 | 3 | 2 | 1 | 2 | `8c50b84b8eb2` | 维持原权重 |
| 3 | 3 | 2 | 1 | 0 | `8c50b84b8eb2` | 复用候选，维持原权重 |

前两轮从同一个 `12b9994ccba2` 出发，候选权重确有变化，但未带来评分或报警位置变化。冻结第 1 轮脚本和初始图模型。合成 Val 最佳分及复现分均为 0.962963，模拟 Test 只执行一次，得分 0.972222，七种历史口径均已生成。这些分数不代表真实 K29 效果。

诊断三组均执行成功，在这份脚本上没有观察到影响。[诊断专项测试](../../tests/test_graph_diagnostics.py) 另外验证了只增加复核、实际改变修复、完全忽略图信号及相同输入不稳定时停止归因。诊断前后校验了脚本、原表、预测和基准产物。

## 服务器真实实验

- 服务器发布目录为 `~/datacleanagent_joint/releases/rgcn-agent-evidence-exp04/`，运行目录为 `~/datacleanagent_joint/runs/k29_mimicraw_1p6_rgcn/exp04/`。源码清单摘要为 `860ef9762ff5394e1ba5b96a97d4051e45c31bc7b0aeff4a259825a8d27d75c7`。
- 预检通过。MiniMax-M3，四个技能，12 张目标表。沿用初始权重、种子 666、最多 20 轮、耐心 3、微调 2 个 epoch、学习率 0.00003、伪标签损失权重 0.25。相较于上一次服务器运行配置，只修改项目路径与实验输出路径。
- 北京时间 20:38 启动真实 Val。Train 112,984 格，Val 728,158 格，图特征和初始预测均命中缓存。检测完成仅表示图输出可用。
- 逐轮查看 `val/host/rounds/round_*/round.json` 中的三类样本、优化步数、候选权重、采用状态和得分。最后核对 `val/host/run_report.json` 与 `val/host/diagnostics/report.json`。冻结后只有正式 Test 报告可以作为测试分数。
- 本次从独立的 validate 入口启动，不会自动执行正式 Test。预检时数据卷可用约 292 GiB。之前容量报告中 Test 理论最低约 99 GiB，极端高基数情形估算约 803 GiB。后者是规划情景，实际需求尚未确定。执行正式 Test 前需复核剩余空间和冻结包。

