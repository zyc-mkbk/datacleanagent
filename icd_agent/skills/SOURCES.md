# 来源及许可

- [OpenMed coding-icd10](https://github.com/maziyarpanahi/openmed/tree/d107fec6d7e741b203c2f756bfcf8e2c307a61ca/skills/coding-icd10) 使用上游原文和章节参考，保留 [Apache 2.0 许可](LICENSE) 与 [NOTICE](NOTICE)。独立 ICD 查询与可选联合查询均可加载这份指南。该指南用于理解 ICD-10-CM/PCS 规则。独立 ICD 查询使用 [NLM ICD-9-CM](https://clinicaltables.nlm.nih.gov/apidoc/icd9cm_dx/v3/doc.html) 与 [CDC ICD-10-CM](https://ftp.cdc.gov/pub/health_statistics/nchs/publications/ICD10CM/2026/) 公开字典。以下 MONDO 与 MIMIC 说明仅涉及可选联合流程。
- [Mondo Disease Ontology](https://mondo.monarchinitiative.org/) 由 Mondo 项目维护，使用 [2026-12-01 版](https://github.com/monarch-initiative/mondo/releases/tag/v2026-12-01) 的 `mondo.json`，遵循 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。本项目在本地筛选活动疾病分支、提取映射与层级，保留本体 ID 与来源。参考 [MONDO 下载与许可](https://mondo.monarchinitiative.org/pages/download/)、[数据来源](https://mondo.monarchinitiative.org/pages/sources/) 和 [SKOS 映射关系](https://www.w3.org/TR/skos-reference/#mapping)。外部标识仅指向其他来源，使用这些数据库的内容时仍须遵循各自的许可。
- [MIMIC-IV 3.1](https://physionet.org/content/mimiciv/3.1/) 使用获准访问的本地词典，不随代码分发。独立演示采用 [NLM 公开 ICD-10-CM 查询](https://clinicaltables.nlm.nih.gov/apidoc/icd10cm/v3/doc.html)。

| 上游文件 | 校验值 |
| --- | --- |
| coding-icd10/SKILL.md | Git blob `dc99b34f3d63a8f9d49d9a25aa1945f48ad8f66a` |
| coding-icd10/references/icd10-chapters.md | Git blob `16fc34b9697ed2424c0733df0ffe3aebc800580c` |
| mondo.json | SHA-256 `dbd44dd0fa449bb854f155ad61f52e6d289ad086d47a806c915979813d671030` |
