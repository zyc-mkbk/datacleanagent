# MONDO 疾病本体接口

[AgentScope 入口](agent.py) 中的 `build_agent` 负责创建 MONDO Agent。[词典检索](connector.py) 可独立运行。`./dataclean mondo --demo --online --relations` 会用项目配置的 MiniMax-M3 启动独立会话并计费。不加 `--online` 时只查本地词典。

直接输入英文疾病名、精确同义词或 MONDO 编号。查询不需要 ICD 编码、MIMIC 字典或队列数据。

```bash
conda activate dataclean
./dataclean mondo --prepare
./dataclean mondo --relations 'ventricular fibrillation'
./dataclean mondo MONDO:0000190
./dataclean mondo --csv diagnosis.csv.gz --column diagnosisstring --leaf '|' --relations
```

最后一条命令将层级诊断名称分隔后的末段用作检索词。完整的病历、否定描述及复合诊断需要先做语境判断，末段命中不能证明临床诊断已得到确认。只有一个明确条目时才返回直接父类、子类、精确同义词及本体原有的外部标识。每类取第一页，最多 12 条，`more` 表示尚有后续记录。外部标识不触发对其他知识库的调用。

默认使用本机版本。为单个公开示例加 `--online` 可调用 MiniMax-M3 写脚本查证，会产生模型费用。MONDO 会话不加载 ICD Skill。

数据使用 [Mondo Disease Ontology 2026-12-01](https://github.com/monarch-initiative/mondo/releases/tag/v2026-12-01)，由 Mondo 项目维护，遵循 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。本机解析活动疾病分支和词条关系，保留原标识、版本及来源。详情见[发布与许可](https://mondo.monarchinitiative.org/pages/download/)及[数据来源](https://mondo.monarchinitiative.org/pages/sources/)。默认文件为本目录下的 `.local/mondo.json`。

[统一接口](../knowledge/README.md) · [单独查 ICD](../icd_agent/README.md) · [可选联合查询](../icd_mondo/README.md)
