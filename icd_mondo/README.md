# 可选的 ICD 到 MONDO 联合查询（保留旧流程）

清洗完成后单独运行。程序按表类型、ICD 版本和编码去重，给每个不同的编码建立映射。同一个诊断出现多次，只查一次。原来的诊断表、操作表和清洗结果保持不变。

## 先跑一个公开示例

```bash
cd /Users/mac/PycharmProjects/datacleanagent
conda activate dataclean
./dataclean icd-mondo --prepare
./dataclean icd-mondo --demo --relations --focus hierarchy
```

第一次准备时从 [MONDO 发布页](https://github.com/monarch-initiative/mondo/releases/tag/v2026-12-01) 下载约 108 MB 的本体到 `../mondo_agent/.local/mondo.json`。已有文件时只核对版本和 SHA-256。后两步的本体查询都在本机进行，无需知识库 Key。

示例来自 [NLM Clinical Tables](https://clinicaltables.nlm.nih.gov/api/icd10cm/v3/search?terms=I49.01&sf=code&df=code,name)，内置 ICD-10-CM I49.01（心室颤动）。它不读取 K29 或 MIMIC。想看 MiniMax-M3 自主读取 Skill、写脚本和选择关系时再运行下行，按量计费。

```bash
./dataclean icd-mondo --demo --online --relations --focus hierarchy --max-requests 12
```

## 处理本机清洗结果

```bash
# 本机 K29 诊断表和操作表，全部去重编码
./dataclean icd-mondo --all-tables --all --relations
# ICD-9-CM 和 ICD-10-CM 各选使用频次最高的 15 个诊断
./dataclean icd-mondo --all-tables --pilot
# 只看映射表里指定的一个项目，D 表示诊断，P 表示操作
./dataclean icd-mondo --all-tables D0001
# 已知版本和编码，直接在本机查 MIMIC 词典，需保留前导零
./dataclean icd-mondo --version 10 I49.01
./dataclean icd-mondo --version 9 --procedure 00.66
```

`--all-tables`（也可写 `--k29`）使用[项目公共配置](../lib/terminology/k29.py)指定的 K29 清洗结果目录和 MIMIC-IV 3.1 字典目录。只从 `diagnoses.csv`、`procedures.csv` 提取 `icd_version` 与 `icd_code`，用相应的 `d_icd_diagnoses.csv.gz`、`d_icd_procedures.csv.gz` 补充名称。源文件指纹不符时停止。手动输入也使用这两份本机词典。当前不从病历文字推断新诊断，也不做 ICD 版本互转。

### Agent 如何工作

默认模式只做本机字典和本体查找。加 `--online` 才会让 Agent 参与。处理受限制数据前，应确认有权向模型服务传送对应的术语信息。K29 联网时需指定项目代号、`--pilot` 或 `--all`。建议先指定单个代号，不要直接对整批加 `--online`。

1. 对齐阶段使用 AgentScope 2.0.12 和 MiniMax-M3。每个有词典名称的诊断单独开一个会话。Agent 阅读 OpenMed 的 `coding-icd10`，通过原生 Write 和 Bash 等工具在 macOS 隔离区编写并执行 Python 脚本。脚本只能查询当前编码、候选、名称片段和已见的 MONDO 词条。模型能看到标准编码、名称、编码体系、候选数量及调取的本体内容。患者记录、项目频次、患者标识及凭据不会作为输入。
2. 只有实际读取 Skill、成功运行脚本、核查目标词条且 Agent 建议符合唯一明确的等价关系时，才填入 `mondo_id`。代码只对诊断做疾病对齐。ICD-9-CM 操作与 ICD-10-PCS 保留操作名称。
3. 加 `--relations` 时对已有建议的 MONDO ID 去重。在线模式用独立会话调用 `query_mondo_relations`，只提供当前 MONDO 术语和查询目标。离线模式直接取指定关系的第一页。每页 12 项，`more` 为真表示还有后续内容。每个在线知识会话最多查询 3 次。默认 `--focus auto`，也可指定 `hierarchy`（直接父类与子类）或 `aliases`（精确同义词及部分外部标识）。
4. 使用现有 MiniMax-M3 配置及两把 Key 的切换机制。整批模型请求默认上限 24 次，包括重试和知识关联。每个诊断的对齐最多 8 次，每个疾病的关联最多 5 次。一次对齐通常需要多次请求，批量运行前按需要显式设置 `--max-requests`。预算耗尽时保留已完成工作，未执行项目明确标出，命令以非零状态退出。

## 如何读结果

输出在 `icd_mondo/output/runs/<批次>/`。映射表按文本导入，避免电子表格软件去掉 ICD 前导零。整个目录按源数据要求保存在本机。

| mapping.csv 的 status | 含义 |
| --- | --- |
| suggested | MONDO 只有一个候选，且对相同美国编码体系有明确的 exactMatch，无冲突。仍是映射建议，未经人工确认。 |
| review | 普通交叉引用、仅名称相同、宽窄关系、歧义或 Agent 存疑。可能的单项候选放在 candidate_id，绝不写到 mondo_id。 |
| unmatched | 目前的查找方式没有返回候选。 |
| icd_only | 操作编码只关联本机 ICD 词典。 |
| icd_unknown | 对应版本的词典中没有找到该编码。 |
| failed / budget_limit / not_run | 调用失败或证据不足、达到请求上限、未运行。 |

`local_status` 是运行 Agent 前的本机结论。普通 ICD9 交叉引用不能直接作为 ICD-9-CM 等价证据。判定方向为 MONDO 到 ICD。WHO 版 ICD-10 与美国 ICD-10-CM 分开处理。建议比例衡量当前规则的覆盖范围，不能作为准确率。

- `evidence.jsonl` 每行是一项的候选和依据。用映射表里的 `evidence_line` 定位。在线记录区分 Skill 注册、实际阅读、脚本执行和决定。
- `knowledge.json` 只在选择知识关联时生成。按 `items` 找对应 ID，再看 `terms` 的来源、版本、调用和结果。
- `summary.json` 给出编码数、源表记录数、分组状态、实际模型请求数和用时。完成表示程序运行完毕，可能仍有待复核项。
- `locked.json` 保存结果和本体的校验信息。保留原批次文件。复用时用对应的本机来源重新核验，另存到 `icd_mondo/output/knowledge/`。

```bash
# 把 batch 设为之前 --demo --relations 打印的结果目录。只看已有证据时，完全离线
python -m icd_mondo.knowledge "$batch" DEMO
# 重新查同义词和外部标识，不重做对齐
./dataclean icd-mondo --reuse "$batch" --relations --focus aliases DEMO
```

[OpenMed 及本体来源、版本与许可](../icd_agent/skills/SOURCES.md)
