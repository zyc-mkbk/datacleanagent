# K29 图检测与联合清洗

此配置使用 `K29_v2_rawerror_test1.6pct_4.2M_mimicrawerror`。Train、Val、Test 分别有 10、20、8,092 个住院 ID，每个切分包含 28 张原表和 12 张目标表。配置沿用第二版全局 1∶1 R-GCN、seed 666 和固定源阈值，模型与清洗代码按同轮 Val 研究表综合分选优。Train 的 12 张表必须全部通过重放，才能晋级及产生微调样本。

代码来自 `graph-updata` 工作区（基点 `0283da9e` 及该工作区的复核改动），已接至此项目的 AgentScope Worker。运行代码、工具和评分器从本项目加载。配置中的外部路径指向已核验的模型、嵌入和源监督资产。使用本项目私有模型配置中的 MiniMax-M3。工具调用和技能读取记录于各轮 `round.json` 的 `agent` 项。

## 运行

从项目根目录执行，使用安装过 `requirements-graph.txt` 的 Python 3.11 独立环境，激活环境后运行下列命令。macOS 使用 sandbox-exec，Linux 图流程使用 bubblewrap 和 libseccomp。Linux 的在线 Worker 可以访问模型接口，修复、转换和冻结重放在断网沙箱中执行。

```bash
config=examples/k29_graph/val_config.json
prompt=examples/k29_graph/prompt.md
python dataclean graph validate --config "$config" --prompt-file "$prompt"
python dataclean graph preflight --config "$config" --replay-timeout 14400
```

Val 开始前核对配置中的模型 SHA-256。源嵌入只在收到合格的微调样本后使用，K29 的配置允许等待已校验的源嵌入目录原子发布，最长 24 小时。训练只接受原始值和修复值的合格复核标签，并回放源训练折。每次新实验须使用独立的实验目录。首次预检在 Train 原表上重放选出的模型和代码。

```bash
dirty=datasets/注入错误数据集/k29/K29_v2_rawerror_test1.6pct_4.2M_mimicrawerror
clean=datasets/常规数据集/K29_clean_eval_10_20_rest
python dataclean graph test --config "$config" --test-raw "$dirty/test/raw" \
  --test-gold "$dirty/test/reference" --clean-root "$clean" --capacity-report "$dirty/graph_capacity_1p6.json" \
  --replay-timeout 604800 --scoring-timeout 86400
```

本次服务器数据目录已包含宿主按 28 张 Test 原表结构核对的容量报告 `graph_capacity_1p6.json`。Test 入口在重放前读取这份报告。大数据集应按实际磁盘、内存和实测吞吐量配置运行时限。实验的 `val/host/run_report.json` 记录选中的权重、代码轮次和重放分。`preflight/host/preflight_attestation.json` 绑定冻结快照。正式 Test 在独立目录中只执行一次，无在线模型。

## 评分

研究表综合分对照每个切分的 12 张目标表。逐格检测与修复分使用同一切分的干净原表、注入记录与逐格证据，按宿主原始坐标对齐，物理插入行单独计数。1.6% 重建日志的整行标记保留原坐标。聚合报告分列原表差异、日志目标与有溯源的原生修复目标；不同口径可以重叠。每份逐格报告分别汇总全字段、`icu/chartevents.charttime` 和其余字段。原始图报警、联合报警及正确改值分别统计，弃判另列覆盖率。模型或管线已经执行过 Test、但随后宿主评分中断时，对保留的证据包重算即可。

```bash
python -m scoring.score_joint_cells --dirty-split "$dirty/test" --clean-split "$clean/test" \
  --evidence /path/to/result_package/graph_detection.zip --output /path/to/new_cell_metrics.json
```

逐格证据可能包含临床值，留在私有宿主目录。对外报告仅使用聚合统计。

## 原训练服务器上的 K29 实验

服务器部署目录为 `~/datacleanagent_joint`。正式配置、提示词、运行日志及各阶段产物存放在 `runs/k29_mimicraw_1p6_rgcn/exp02/`。程序在 `app/`，Python 环境在 `venv/`。模型设置从权限为 0600 的 `app/model_config.local.yaml` 加载。该文件位于代码发布清单之外。

服务器终端可用以下命令查看进度。每个已完成的验证轮次生成一个 `round.json`。运行时的图检测和研究表评估有各自的耗时，出现轮次目录仅表示该轮已开始。

```bash
cd ~/datacleanagent_joint
run=runs/k29_mimicraw_1p6_rgcn/exp02
tail -f "$run/launcher.log"
```

正式运行只向宿主图检测及冻结图重放分配选中的 GPU。Linux 的 `DCA_GRAPH_CUDA_DEVICE` 使用该卡的物理编号，`CUDA_VISIBLE_DEVICES` 使用对应 UUID。Train 与 Val 的两份参考有不同的可见范围，Test 只重放冻结包，宿主在单独的评分进程中打开参考表。
