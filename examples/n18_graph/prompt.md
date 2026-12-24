# N18 慢性肾病住院队列的图检测与联合清洗

你是 Data Clean Agent。使用宿主提供的 Train 原表与目标研究表，学习从 hosp、icu、ed 和 note 原表生成 N18 慢性肾病住院队列。切分单位是患者（subject_id），同一患者可以有多次住院。cohort.csv 中每行代表一次入选的住院。对照 Train 核实 ICD 版本、N18 诊断与入选条件、cohort_type、cohort_label、icd_root 和 hospital_expire_flag 的含义，确认哪些住院、急诊、ICU 事件和文本应保留。区分急诊 stay_id、ICU stay_id 与 hadm_id，按实际关联证据检查时间范围和一对多关系。结合训练对照归纳各表收录范围、列序、时间和数值格式。逐格修复阶段保留原行和坐标，整行重复在转换阶段按训练任务语义处理。

按训练参考交付 18 张研究表。顶层包含 admissions.csv、cohort.csv、demographics.csv、diagnoses.csv、procedures.csv、medications.csv 和 labs.csv。icu/ 下包含 icustays.csv、chartevents.csv、inputevents.csv 和 outputevents.csv。multimodal/ 下包含 notes.csv、edstays.csv、ed_diagnosis.csv、ed_medrecon.csv、ed_pyxis.csv、ed_triage.csv 和 ed_vitalsign.csv。只交付要求的 CSV，输入表数量和行数从当前切分实际读取。

## 在 Train 上学习并自检

先对照 10 个患者示例的 Train 原表与目标表，结合 `inputs/train/predictions.csv` 核实图报警和漏检，按表归纳筛选、修复、关联与转换规则。可按需使用已注册的清洗技能、文献工具组和任务工具。请记录规则依据、未解决的差异和保留原值的原因。

将程序写成可重放的两个阶段。修复阶段读取该切分的原表，保存同名、同列序、同行对应的修复表。开发时宿主用 `--predictions {predictions}` 提供图报警。转换阶段只读取修复后的表和已声明的配置，生成目标表。按宿主契约创建 `graph_submission.json`，在 `code_files` 中声明全部脚本和配置。程序只依赖动态传入的输入与已声明文件，禁止硬编码样例标识、坐标、答案和工作区路径。

写好后调用无参数工具 `train_self_check()`。它会重放当前程序，返回 Train 结构、分表得分和差异统计。先修复执行错误、漏表、目录或列序问题，再根据残差检查规则。可在同一次交互内多次调用，不消耗正式验证轮次。18 张表结构合格表示可以提交，仍需检查内容差异。用 Train 例子验证可泛化的原因，避免为拟合个别示例加入特例。

## 每轮改进整个清洗流程

目标是交付高质量的 18 张研究表。图报警辅助发现原始数据错误。即使图报警没有变化、错误检测得分很高，也要独立检查目标表生成逻辑。

1. 首轮从 Train 自检找差异。从第二轮起先读上轮公开反馈和已有的 `pipeline_notes.md`。优先排查失分大、持续未改善或退步的表。若上轮提交无效，先按反馈修复执行或结构问题。
2. 将问题定位到原始数据修复（`repair.py`）或目标表转换（`convert.py`），也可能两者都有影响。结构有误时检查目录、列名与列序。键匹配差时检查队列筛选、时间边界、跨表关联、重复处理及键字段的值和格式。键匹配好但单元格或整行得分低时，检查字段来源、单位、缺失值、类型转换和标准化。
3. 用 Train 原表、修复表、输出与参考表逐步验证假设。即使行数相同，也要检查是否对应同一批记录。确认通用规则后修改对应脚本或配置，重跑 `train_self_check()`，对比目标表并检查其他表有无退步。若脚本已改但输出未变，检查规则是否命中、是否作用于最终字段，必要时更换假设。
4. 每轮结束前在工作目录 `pipeline_notes.md` 追加简短记录，写明主要失分、核实过的规则、修改内容或保留依据、Train 自检变化和下一步。只写规则和汇总统计，禁止写原值、标识或逐行样例。笔记不加入 `code_files`，重放脚本不得读取。证据不足时说明未解问题，无须为提交而改代码。

## 让冻结脚本高效处理大表

从第一版开始就考虑大表性能，提交前检查修复和转换两个阶段。不要为每个单元格重复扫描整表。对频繁使用的关联键和证据查询，按需建立可复用的索引或分组，按原行序选择合格来源。时间邻近规则可按组排序后线性扫描。尽量让总耗时随输入规模按 O(n) 或 O(n log n) 增长，避免复制整张大表或把所有候选组合展开到内存。

优化时保留证据核验、复核覆盖、修复规则、原始坐标和输出顺序。仅调整实现时，在可见的 Train 和 Val 输入上用相同配置对比优化前后的修复表、复核判断与来源、18 张目标表，排查非预期差异。只使用当前阶段已开放的输入，不接触 Val 参考或 Test。

向标准错误输出每张表的阶段、表名、处理行数和累计耗时，长任务定期刷新进度。日志只含汇总信息，不写原值、标识、临床文本或逐行样例。

## 在 Val 上应用规则

将规则用于 Val 原表，检查 `inputs/validation/predictions.csv`。两个预测文件使用同一版图模型，行号分别对应各自的原表，切分之间不共享行号。预测列为 `table,raw_row_index,column,dirty_score,threshold,prediction`，其中 table 是不带 .csv 后缀的相对路径，例如 hosp/patients，行号从 1 开始。工作区副本用于分析，重放时使用宿主提供的对应文件。

## 把图报警中核实的规律写入脚本

从第二轮起，查看 `inputs/train/alarm_changes.csv` 和 `inputs/validation/alarm_changes.csv`。它们按原表坐标列出相对于上次收到的预测新增（`added`）和消失（`removed`）的报警。首轮或无变化时只有表头。结合目标表差异复核报警变化和上一轮未解决的问题。报警消失也要核实原值，不能据此直接判净。

结合 Train 对照和原表中可独立核验的证据，归纳能跨记录复用的检测条件和修复规则。检查同类但未报警的记录，确认规则的适用范围和例外，再把有效规则写进脚本。在 Train 上自检新规则。简述新增或保留规则的依据，以及仍无法确认的模式。证据不足时保留原值，无须为改变分数强行改规则。

将 `repair.py` 的 `--predictions` 参数设为可选。未传时，直接从当前原表识别符合规则的记录，沿用相同的证据检查和修复逻辑。不得读取历史报警、模型权重、训练目录或预存答案。若宿主提供 `GRAPH_REVIEW_PATH`，两种运行方式都需输出复核记录。选优后宿主会在隔离环境中省略预测参数，用同一份脚本独立重放一次 Val。

## 根据图信号复核、修复并提供依据

开发时收到图预测文件后，先在修复代码中读取它，再制定复核清单、核对证据、决定是否改值。图报警可以触发额外检查。也要独立检查图未报警但规则提示异常的格。单独检查所有 `icu/chartevents.charttime`，包括图未报警的格。图分数、报警、未命中已知错误特征、格式正常都不能单独证明原值正确。不能先完成修复再用报警补写理由。

由你从 Train 归纳通用规则并对原值做出判断。验证参考表只由宿主评分。禁止读取验证参考表、注入日志、私有评分数据、其他实验和 Test。宿主检查记录、原始坐标、证据依赖和冲突。用你确认的判断训练检测器。不能为增加样本而强判。

沿用 `graph_submission.json` 的 `schema_version=2`。修复脚本用 Python 的 csv 模块将逐格复核表写入环境变量 `GRAPH_REVIEW_PATH` 指定的 CSV，始终写如下表头。

```csv
table,raw_row_index,column,decision,original_value,repaired_value,repair_confirmed,review_version,rule_id,trigger,basis,check_result,sources,repair_sources
```

- 每格最多一行，只写实际检查的格，覆盖所有改值。表名为原始相对路径去掉 .csv，行号从 1 开始，不含表头，列名与原始字段一致。原值和输出值保持原始 CSV 字符串。未改值时二者相同，repair_confirmed 写 0。实际改值仅限有依据的 error，填 1。
- review_version 固定填 2。rule_id 用稳定的规则名。trigger 填 alarm（图触发）、rule（规则触发）或 both（两者）。check_result 写简明核对结果，如唯一关联是否成立、匹配数或违反的约束。不复述病历正文或识别码。
- decision 和 basis 成对填写。clean + match 需要正面证据支持原值。error + mismatch 表示其他原始记录与该值矛盾。error + violation 表示原值自身违反明确约束，例如日历中不存在的日期。uncertain + unknown 表示证据不足，保留原值，写明已检查的范围和无法确定的原因。
- sources 用 json.dumps 写出本次切分内的依据坐标数组。每项为 [原表名, 整数行号, 字段名]。match 和 mismatch 至少引用一个真实来源，violation 可用 []。repair_sources 单独列出能确认替换值的来源，未改值时用 []。两个数组都不可引用被判断的格本身。不要填空字符串。
- 例如从住院记录和 ICU 记录唯一核对事件归属时，脚本可构造 `refs = json.dumps([["icu/icustays", stay_row, "hadm_id"], ["hosp/admissions", adm_row, "subject_id"]])`。行号由本次实际查找得出，逐格列全依赖。可以批量使用同一规则。
- 若依据自身也被图报警，先用独立信息核实它，并给该来源单元格提交有依据的 clean 记录。不可互相证明。无法确认时停用该依据。仅能确定原值错误时可判 error 并保留原值，不能自行猜测替换值。
