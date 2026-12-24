# K29 图检测与联合清洗

图实验支持 `k29-1p6` 和 `k29-4p7`。样例配置使用 1.6%。运行 4.7% 时，将 `benchmark_profile` 设为 `k29-4p7`，四个 Train 和 Val 输入路径均使用 `K29_v2_rawerror_test4.7pct_14.1M_mimicrawerror`，实验目录和图缓存目录分开设置。Train、Val、Test 分别有 10、20、8,092 次住院，每个切分包含 28 张原表和 12 张目标表。实验选优以 12 张研究表的 Val 综合分为准，错误检测与修复效果独立报告。

[本地合成验收记录](LOCAL_VALIDATION.md) 包含测试环境、复查命令、训练步数和已验证范围。

## 每轮如何运行

1. 宿主用当前权重检测 Train 和 Val 原表，核对切分、输入摘要、模型和预测摘要，再发布 `inputs/train/predictions.csv` 与 `inputs/validation/predictions.csv`。工作区只收到预测副本和报警变化清单。缓存按原表目录、数据内容、模型包、编码器和推理配置区分。
2. Agent 先对照 Train 原表、参考表和 Train 图报警开发两阶段脚本。写好 `graph_submission.json` 后可反复调用无参数的 `train_self_check()`。宿主用独立临时快照重放当前程序，只返回 Train 的结构、分数和差异计数。每次调用记入工具统计，沿用每轮 10,000 次内部迭代上限。
3. Agent 用 Val 原表和对应图报警检查通用规则。正式提交时宿主重新取快照并重放。Train 需要能执行并交付清单中的 12 张表，相对路径、列名与列序吻合。缺行、键不匹配或值不同体现在内容分。结构失败占用一次提交，保留原有耐心，不启动微调。最多提交 20 次，连续 3 次有效评分未提高或达到目标分时停止。
4. 修复程序逐格复核，按原坐标保留行序。对明确修改必须提供复核记录。由 Agent 提供判断和依据，宿主核对表、行、列、原值、输出与证据依赖。只有正式 Val 提交能新增训练标签。Val 参考表仅用于宿主评分。
5. 每轮只从正式提交中提取一次证据。证据集改变时从同一份初始权重 θ₀ 训练候选，联合源训练折 0、1、2 和所有有效 Val 标签。默认 seed 666，2 个 epoch，学习率 0.00003，伪标签损失权重 0.25，保持初始阈值。相同证据集可复用候选。将 `adaptation_enabled` 设为 `false` 可固定 θ₀。
6. 宿主在相同代码和原始输入上比较新旧模型。更高分可切换，同分且 Val 报警的单元格发生变化时可在后续轮次试用。退步、训练失败或候选重放失败时保留有效旧权重。比较重放不再收集证据，也不另计轮次。最终取最早达到有效最高分的组合，再次通过 Train 结构检查、复现 Val 综合分后才能冻结。

### 报警变化与独立执行

每轮在两个切分的 `predictions.csv` 旁发布 `alarm_changes.csv`。宿主比较上次和本次实际展示给 Agent 的私有预测副本，忽略只改变分数而未跨越阈值的情况。文件只包含表、原始行号、列和 `added` 或 `removed`。首轮或没有变化时只有表头。每轮的 `round.json` 在 `input_alarm_changes` 中记录各切分的变化数量。原有 `alarm_changes` 仍描述本轮权重比较。

开发时 `repair.argv` 继续传入 `--predictions {predictions}`。脚本把该参数设为可选，转换脚本不依赖图。宿主选优并复现最佳组合后，在断网沙箱内移除预测参数，使用同一份代码和 Val 原表独立运行一次修复与转换。修复阶段照常写入 `GRAPH_REVIEW_PATH`。检查不加载图模型、不访问参考答案、不产生训练样本，也不消耗正式轮次或 Test。

`host/standalone_check.json` 记录选中轮次、代码摘要、无图调用参数和两阶段的文件比对。参数相对于 `host/reproducible_snapshot/pipeline/`，转换阶段的 `{raw_root}` 指修复后的目录。执行失败或表结构错误会返回 `STANDALONE_CHECK_FAILED`，保留已选轮次及错误阶段，停止冻结和自动 Test。只要结构合格，内容不同会单独列出差异表，`standalone_identical` 为 `false`，该脚本不能沿用带图成绩。即使两组表相同，检测指标仍需按实际复核口径分别计算。

该检查只验证脚本可独立交付。原有 `dataclean graph test` 入口仍执行带图冻结包。已有冻结包及其 Test 记录保持原样。

### 正式 Val 反馈

每轮选定代码和图权重后，宿主只对该组合生成一次反馈。整体及每张目标表的 `score_components` 给出表结构、键结构、按行对齐的单元格、整行完全匹配四项 F1，权重依次为 10%、20%、40%、30%。原有选优和早停仍用综合分。

新 K29 实验统一使用 `final`。Val 每轮只反馈选中组合的 `error_detection` 和 `error_repair` 的精确率、召回率、F1，保留三位小数。Test 使用同一个评分函数，报告保留完整精度。综合分、候选选优、图训练与早停逻辑保持不变。

- `validation_clean_split` 指向宿主独占的干净 Val 目录，包含 `raw/` 和 `keys.csv`。也可在 `graph validate` 和 `graph run` 使用 `--clean-root` 指向其父目录。两处同时设置时须一致。启动前检查档位清单、切分、行对齐和原生错误记录。
- 以标准 `reference` 的表头和来源映射确定交付列。K29 的 11 张原表共 77 列。衍生的 cohort 不重复计分。Agent 漏交字段不会减少分母。逐格评估覆盖所有可对齐的原始行，物理新增行只参与结构核查。对齐时按稳定字段分组，核查相邻复制及插入的来源。如果多个对齐方案会改变评分，拒绝给分。
- 对比注入前和注入后原表。在原始坐标上用 `mimic_native_error_log.csv` 的 `repaired_value` 覆盖原生错误目标，每格只计一次。两份旧注入日志保留，final 无需读取它们。
- 只统计脚本明确判为 error 的报警。正确值误报计检测 FP。改到正确目标计修复 TP，改错计 FP，原来有误且未恢复同时计 FN。仅 `icu/chartevents.valuenum` 和 `icu/inputevents.amount` 采用有限十进制数等值比较，其他字段按字符串比较。只改变数值格式不计实际修复。
- 每轮私有明细保存在 `feedback_cell_metrics.json`，公开反馈的 `error_metrics_scope` 为 `final`。未定义比率为 `null`。证据或对齐不合法时指标标记为 `UNAVAILABLE`，不改用旧口径。Train 自检、候选比较和诊断不增加反馈机会。

### 跨轮清洗反馈与工作笔记

每轮检查修复和转换两个阶段。首次提交先用 Train 自检发现问题。从下一轮起，任务消息在 `Feedback` JSON 之前附上中文摘要。摘要列出得分最低的三张未满分表，另列本轮降幅最大的表（如尚未包含）。行数差、键匹配和字段差异仅提示排查方向。Agent 需要在 Train 上验证假设，核实后再修改脚本。图报警没有变化时也要检查转换。

| 记录位置（相对于 Val 实验目录） | 内容 |
| --- | --- |
| `host/rounds/round_NNNN/round_summary.md` | 该轮公开反馈的中文阅读版。最后一轮也会保留 |
| `host/public_feedback/round_NNNN.json` | 原有评分与新增的 `progress`，各表的 `score_delta` 是相对上一次有效反馈的分差 |
| `host/rounds/round_NNNN/round.json` | `progress` 及 `notes_status`。笔记状态按普通非空文件元数据记为 `UPDATED`、`UNCHANGED` 或 `MISSING`，不判断笔记内容 |
| `agent_workdir/pipeline_notes.md` | Agent 按提示追加的工作笔记，记录失分、假设、修改或保留依据、自检和下一步。宿主不读取正文，笔记不进入冻结包 |

`progress.previous_round` 指上一次实际反馈给 Agent 的有效轮次，跳过无效提交。`score_delta` 和 `train_score_delta` 分别比较两轮的 Val 综合分和 Train 分。`table_counts` 汇总各表得分的升降和持平数，`stale_rounds` 沿用选优器的早停计数。首次评分没有对照，变化字段为 `null`。

`progress.changes` 比较每轮最终采用的组合，包括回退或候选重放。宿主按提交清单识别两个入口脚本，单独比较其他代码和配置、实际权重、Val 修复表和目标表。各表按相对路径和 SHA-256 比较文件字节，换行变化也会计入。反馈只给出各类变化标记和表数量。得分持平时仍可发现内容变化。文件比对不可用时 `changes` 为 `null`，不影响评分。该对比不重新调用模型、不增加评估次数，也不用于图训练、选优或早停。

### 复核格式与训练证据

[提示词](prompt.md)列出完整 CSV 契约。`graph_submission.json` 仍使用版本 2，扩展的复核 CSV 单独标记 `review_version=2`。历史七列文件可以重放。新版正式提交读到旧格式会记录 `legacy_without_basis`，不会把旧判断直接加入训练集。独立历史审计保留旧规则。

| 原值判断 | 证据 | 训练标签 |
| --- | --- | --- |
| error | 自身违反明确约束或与可追溯来源矛盾 | raw_error |
| clean | 有明确来源支持原值正确 | raw_clean |
| error 且实际改值 | 原值判错成立，替换值另有可靠来源 | raw_error 与 repaired_clean 分属两个视图 |
| uncertain 或未复核 | 证据不足 | 不新增标签 |

修复前先用图报警触发检查，独立检查疑似漏检。Agent 给每个复核格提供规则名、触发方式、核对结果、原值证据和替换值证据。宿主不代替 Agent 裁决业务真值。原始行号从 1 开始，来源限本次切分的原始单元格。依据也被报警时必须提供该来源的独立判净证据。缺证、冲突、循环依赖和默认判净均不能形成新样本。原始错误能独立证明、替换值无法证明时只学习原值错误。

重复判断不增重。未复核或弃判保留既有证据。相反判断暂停原值和相关修复，单独的替换值冲突只暂停修复。来源被证实错误时，沿依赖关系撤回受影响的样本和相应模型。后续轮次需要新的证据来源才能恢复。每次以原表及当前有效的替换值重建修复视图。失效组合不能参与选优，当前权重失效时改用初始权重重评。

### 两类比较

每轮有候选模型时，`round.json` 中的 `model_comparison` 记录真实新旧模型在同一份程序上的逐格复核、实际修复、输出文件与分数变化。表内容以字节摘要比较，表分按正式评分器计算。模型生成、采用、冻结分别记录。查看 `evidence_audit`、`pseudo_label_counts`、`optimizer_steps`、`fit_executed`、`adaptation_status`、`candidate_adopted` 和模型摘要来区分无样本、复用、训练成功、训练失败与回退。

选优、复现并冻结后自动在独立目录重放 Val。固定转换阶段的图信号，仅对修复输入做相同输入、阈值同侧改分和跨阈值改分三组检查。对每个报警状态和原复核结论的组合，最多随机选 16 格，种子来自配置。不使用私有真值选样。相同输入不稳定时报告 `UNSTABLE_CONTROL` 并停止归因。其余情况下分别报告未观察到变化、只影响复核或影响修复。只改变 trigger 不算实质复核。该检查不训练、不调用在线模型、不改变选优、不占用 Test。人工调整后的得分不能说明真实权重改善了效果。

## 运行前检查

请用 Python 3.11、AgentScope 2.0.12 及 `requirements-graph.txt` 对应的环境。macOS 使用 sandbox-exec，Linux 使用 bubblewrap 和 libseccomp。只有在线 Worker 使用模型接口。修复、转换和冻结重放均在断网沙箱中执行。

`val_config.json` 是本机路径示例。复制配置后核对切分、12 表清单、模型包、源图、监督、源嵌入和本地编码器的实际路径。请将 `experiment_dir` 指向未使用的独立目录，历史示例为 `exp03/val`，请为新实验改用全新路径。相对路径以配置文件为基准。服务器需重新映射资产路径，实测设备与批量。在线模型默认 MiniMax-M3，私有设置保存在权限为 0600 的本机配置文件中。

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

新实验在 Val 的 `run_manifest.json` 中记录 `error_metrics_scope=final`，Test 和补算沿用该标记。旧版图实验没有这个标记，按原记录保留历史口径。要对已保存的宿主证据另算 final，可用以下命令生成单独的聚合 JSON，不调用模型或重跑 Test。证据支持每轮的 `combined_predictions.csv`、图版的 `graph_detection.zip`，以及独立脚本版结果表旁的 `script_reviews.zip`。输入必须来自已核对的同一实验和切分。

```bash
python -m scoring.final --dirty-split "$dirty/test" --clean-split "$clean/test" \
  --evidence "$package/script_reviews.zip" --output "$audit/test_final.json"
```

| 实验目录内的文件 | 用途 |
| --- | --- |
| `val/host/rounds/round_*/round.json` | 模型调用、工具、时长、自检次数、证据计数、候选得分与切换决定 |
| `val/host/rounds/round_*/self_checks/` | 每次自检的程序摘要与 Train 汇总 |
| `val/host/diagnostics/report.json` | 自动诊断的样本分组、预测摘要、三组变化、耗时与状态 |
| `val/host/selection.json` | 历轮组合、撤回与重放失败、当前最佳 |
| `val/host/run_report.json` | 最佳轮次、复现分和冻结包摘要 |
| `preflight/host/preflight_attestation.json` | 本次冻结包的预检证明 |
| `test/host/test_result_package/` | 12 张研究表和 `graph_detection.zip` |
| `test/host/joint_report.json`、`joint_report.md` | 综合分和各项错误级聚合指标 |
| `test/host/error_metrics/` | 新实验的 `final.json`、来源及完成记录 |

若第一次评分中断，原始 `run_report.json` 保留当时状态，补算完成后查看 `joint_report.json`。宿主私有索引 `test/host/.graph_indexes/`、日志、逐格证据和结果表可能含临床数据，仅对外分享聚合指标。

历史 `exp02` 在服务器的 `~/datacleanagent_joint/runs/k29_mimicraw_1p6_rgcn/exp02/`，对应 Git 标签 `k29-1p6-rgcn-exp02`。新实验请使用独立目录。
