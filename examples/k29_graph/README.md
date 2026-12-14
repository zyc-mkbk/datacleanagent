# K29 图检测与联合清洗

本例用于 `K29_v2_rawerror_test1.6pct_4.2M_mimicrawerror`。Train、Val、Test 分别有 10、20、8,092 次住院，每个切分包含 28 张原表和 12 张目标表。实验选优以 12 张研究表的 Val 综合分为准，错误检测与修复效果独立报告。

[本地合成验收记录](LOCAL_VALIDATION.md) 包含测试环境、复查命令、训练步数和已验证范围。

## 每轮如何运行

1. 宿主用当前权重检测 Train 和 Val 原表，核对切分、输入摘要、模型和预测摘要，再发布 `inputs/train/predictions.csv` 与 `inputs/validation/predictions.csv`。工作区只有预测副本。缓存按原表目录、数据内容、模型包、编码器和推理配置区分。
2. Agent 先对照 Train 原表、参考表和 Train 图报警开发两阶段脚本。写好 `graph_submission.json` 后可反复调用无参数的 `train_self_check()`。宿主用独立临时快照重放当前程序，只返回 Train 的结构、分数和差异计数。每次调用记入工具统计，沿用每轮 10,000 次内部迭代上限。
3. Agent 用 Val 原表和对应图报警检查通用规则。正式提交时宿主重新取快照并重放。Train 需要能执行并交付清单中的 12 张表，相对路径、列名与列序吻合。缺行、键不匹配或值不同体现在内容分。结构失败占用一次提交，保留原有耐心，不启动微调。最多提交 20 次，连续 3 次有效评分未提高或达到目标分时停止。
4. 修复程序逐格复核，按原坐标保留行序。对明确修改必须提供复核记录。宿主另行核验日期和唯一关联。图报警、Agent 判断、Val 综合分均不能单独产生训练标签。Val 参考表仅用于宿主评分。
5. 每轮只从正式提交中提取一次证据。证据集改变时从同一份初始权重 θ₀ 训练候选，联合源训练折 0、1、2 和所有有效 Val 标签。默认 seed 666，2 个 epoch，学习率 0.00003，伪标签损失权重 0.25，保持初始阈值。相同证据集可复用候选。将 `adaptation_enabled` 设为 `false` 可固定 θ₀。
6. 宿主在相同代码和原始输入上比较新旧模型。更高分可切换，同分且 Val 报警的单元格发生变化时可在后续轮次试用。退步、训练失败或候选重放失败时保留有效旧权重。比较重放不再收集证据，也不另计轮次。最终取最早达到有效最高分的组合，再次通过 Train 结构检查、复现 Val 综合分后才能冻结。

### 哪些证据可以用于训练

| 核验结果 | 训练标签 |
| --- | --- |
| 明确日期字段出现不存在的日历日期，无法唯一推出正确日期 | 原值错误 `raw_error` |
| ICU 事件的住院和 ICU 入科记录均唯一、相互一致，能核对患者归属 | 根据实际归属产生 `raw_clean` 或 `raw_error` |
| 原值确实错误，且实际替换为经上述关联唯一核验的正确值 | 同时保留 `raw_error` 与 `repaired_clean` |
| 多个候选、仅有图报警或证据不足 | 不新增标签 |

同一格重复判断不增重。未复核或弃判保留已有证据。相反判断暂停原值及其依赖的修复标签，单独的修复分歧只暂停修复标签。关联冲突恢复需要另一张事件表提供新出现且可独立核验的佐证。缺乏新佐证时保持暂停。每次从原表和有效替换值重建训练视图，训练前核对原表、视图和标签文件摘要。已撤回的标签版本会使依赖它的模型及历史组合失效，宿主重算最佳分和连续未提升次数。当前模型受影响时改用 θ₀ 重评。

## 运行前检查

请用 Python 3.11、AgentScope 2.0.4.post1 及 `requirements-graph.txt` 对应的环境。macOS 使用 sandbox-exec，Linux 使用 bubblewrap 和 libseccomp。只有在线 Worker 使用模型接口。修复、转换和冻结重放均在断网沙箱中执行。

`val_config.json` 是本机路径示例。复制配置后核对切分、12 表清单、模型包、源图、监督、源嵌入和本地编码器的实际路径。请将 `experiment_dir` 指向未使用的独立目录，示例为 `exp03/val`。相对路径以配置文件为基准。服务器需重新映射资产路径，实测设备与批量。在线模型默认 MiniMax-M3，私有设置保存在权限为 0600 的本机配置文件中。

图实验入口使用本项目代码。配置中的外部资产仅用作数据或模型输入。初始权重须与 `expected_initial_model_sha256` 匹配。源嵌入等待上限为 24 小时。为避免临时文件消耗磁盘，部署前按实际可用空间和预估高基数场景规划容量。最低容量检查只用于拦截肯定放不下的任务。

### 跨实验复用图和向量

可选配置 `graph_cache_dir` 指向当前用户专用的宿主目录，例如 `../../graph_cache/k29_mimicraw_1p6`。目录与数据、模型、实验目录分开，权限为 0700。设置后，新实验可从同一位置复用已完成的缓存。不设置时保留进程内复用。缓存包含原值和逐格预测，按原始数据的权限管理，不提交仓库。

| 输入变化 | 图和 Embedding | 检测结果 |
| --- | --- | --- |
| 同一切分，所有输入和推理参数相同 | 复用 | 复用，并向新实验复制预测 |
| 仅权重、阈值或推理种子变化 | 复用 | 重新推理 |
| 原表内容、图定义、编码器、设备或批量变化 | 重新生成 | 重新推理 |
| 修复后的视图变化 | 仅对需要训练的视图按内容单独缓存 | 不用于原表检测 |

缓存写入使用按键加锁和目录原子发布，读取时核对文件摘要。发现不一致会中止，保留现场。首次查询共享缓存时，`detection_report.json` 中的 `feature_cache_hit` 和 `prediction_cache_hit` 分别记录两层命中情况。`cache_hit` 表示直接复用本进程内的检测记录。预检和正式 Test 各自在离线环境使用冻结包，均无权访问开发缓存。

如需从可信的原版 `exp02` 一次性迁移第 1 轮 Train、Val 的初始检测，在服务器项目根目录执行以下命令。新配置需指定同一原表路径、初始模型、编码器和推理设置。迁移读取旧实验的配置、源码摘要清单与检测产物，逐格核对原值、坐标、预测和阈值，按切分最多各抽 8 个批次重做模型推理。不会启动 Agent 或正式 Test。

```bash
umask 077
python -m workflow.import_graph_cache --config "$config" --prior-run "$prior_run"
```

## 分阶段执行

在项目根目录中运行。以下命令会启动正式实验，请将配置变量换成本次实际配置。

```bash
config=examples/k29_graph/val_config.json
prompt=examples/k29_graph/prompt.md
python dataclean graph validate --config "$config" --prompt-file "$prompt"
python dataclean graph preflight --config "$config" --replay-timeout 14400
```

验证报告应为 `SUCCESS_REPRODUCIBLE`，最佳分与复现分相同。预检只重放 Train，验证输入、冻结清单、代码、权重、阈值、推理配置与证据包。确认预检成功且资源足够后，才可在本次验证的冻结包上执行一次正式 Test。

```bash
dirty=datasets/注入错误数据集/k29/K29_v2_rawerror_test1.6pct_4.2M_mimicrawerror
clean=datasets/常规数据集/K29_clean_eval_10_20_rest
python dataclean graph test --config "$config" --prompt-file "$prompt" \
  --test-raw "$dirty/test/raw" --test-gold "$dirty/test/reference" --clean-root "$clean" \
  --capacity-report "$dirty/graph_capacity_1p6.json" --replay-timeout 604800 --scoring-timeout 86400
```

Test 仅对冻结快照和指定原表执行推理与清洗。宿主单独评分。预检失败或容量不足不会占用一次性重放。正式 Test 启动后保留原始启动记录和验证目录内的预约文件，更换输出目录也不能再次执行。旧图包缺少新版绑定记录，请保留历史代码和结果，沿用相应版本核查。

## 评分和补算

测试结果已通过重放且有对应的 `graph_result_seal.json` 时，可以补算中断或缺失的报告。命令不启动 Agent、不训练模型、不重放 Test。

```bash
python dataclean graph rescore --config "$config" --prompt-file "$prompt" \
  --test-raw "$dirty/test/raw" --test-gold "$dirty/test/reference" --clean-root "$clean" \
  --scoring-timeout 86400
```

报告包括研究表综合分、纯图检测、联合检测、实际修复、历史结果包评估。历史七种口径为 `goldv29`、`goldstr`、`v29`、`str`、`oldsw`、`old`、`goldold`。若存在同级 `modification_log_reference_columns.csv`，宿主核对后用它计算七种口径，缺失时使用完整日志并记录来源。逐格评估仍用完整日志和干净原表。原生错误严格字符串修复率单列。对照实验须使用一致的口径和日志。

| 实验目录内的文件 | 用途 |
| --- | --- |
| `val/host/rounds/round_*/round.json` | 模型调用、工具、时长、自检次数、证据计数、候选得分与切换决定 |
| `val/host/rounds/round_*/self_checks/` | 每次自检的程序摘要与 Train 汇总 |
| `val/host/selection.json` | 历轮组合、撤回与重放失败、当前最佳 |
| `val/host/run_report.json` | 最佳轮次、复现分和冻结包摘要 |
| `preflight/host/preflight_attestation.json` | 本次冻结包的预检证明 |
| `test/host/test_result_package/` | 12 张研究表和 `graph_detection.zip` |
| `test/host/joint_report.json`、`joint_report.md` | 综合分和各项错误级聚合指标 |
| `test/host/error_metrics/` | 七份历史报告、原生指标、来源及完成记录 |

若第一次评分中断，原始 `run_report.json` 保留当时状态，补算完成后查看 `joint_report.json`。宿主私有索引 `test/host/.graph_indexes/`、日志、逐格证据和结果表可能含临床数据，仅对外分享聚合指标。

历史 `exp02` 在服务器的 `~/datacleanagent_joint/runs/k29_mimicraw_1p6_rgcn/exp02/`，对应 Git 标签 `k29-1p6-rgcn-exp02`。新实验请使用独立目录。
