# ICD 诊断编码接口

[AgentScope 入口](agent.py) 中的 `build_agent` 负责创建 ICD Agent。[词典检索](connector.py) 可独立运行。`./dataclean icd --demo --online --relations` 会用项目配置的 MiniMax-M3 启动独立会话并计费。不加 `--online` 时只查本地词典。

本地模式独立查询美国 ICD-9-CM 和 ICD-10-CM 诊断字典，不读取 MIMIC、MONDO 或清洗工程的配置。输入可以是有小数点或无小数点的编码，也可以是完整英文名称。版本不明确时，在两本字典里分别检索，返回的每条记录均标明体系。遇到多个候选时保留全部候选。

```bash
conda activate dataclean
./dataclean icd --prepare
./dataclean icd --demo --relations
./dataclean icd --version 9 518.81
./dataclean icd --version 10 'Ventricular fibrillation'
./dataclean icd --csv diagnoses.csv --column icd_code --version-column icd_version
./dataclean icd --csv diagnosis.csv.gz --column icd9code --split ','
```

最后两条命令展示不同的表结构，替换为实际文件路径即可。编码保持字符串格式，保留前导零。不同版本中的相同字符不会直接合并。ICD-10-CM 的 `--relations` 在发布文件存在对应分类标题时返回三位分类。ICD-9-CM 只返回本版提供的编码和名称。

首次准备会分页下载 [NLM Clinical Tables 收录的 CMS 第 32 版 ICD-9-CM](https://clinicaltables.nlm.nih.gov/apidoc/icd9cm_dx/v3/doc.html) 和 [CDC FY2026 初版 ICD-10-CM](https://ftp.cdc.gov/pub/health_statistics/nchs/publications/ICD10CM/2026/) 的表序文件，核对条数和文件指纹，随后可离线运行。码表只有指定版本，不能用于断言其他年份或其他国家的编码无效。ICD-10-CM 的分类标题标为 heading，与诊断码分开。

单个公开示例可加 `--online` 启动 MiniMax-M3，会产生费用。Agent 读取 [OpenMed coding-icd10](skills/SOURCES.md)，使用原生工具自行编写隔离脚本查词。已登记的编码不在此重新诊断。批量 CSV 始终在本机处理。

[统一接口](../knowledge/README.md) · [独立的 MONDO 疾病本体](../mondo_agent/README.md) · [可选联合流程](../icd_mondo/README.md)

旧批次仍在本目录的 `output/` 下，原来的联合命令请改用 `./dataclean icd-mondo`。原有 K29 操作码词典功能随联合流程保留。

## 可选的入组编码核验

参见 [ICD 前缀检索、跨版本证据和冻结重放](COHORT.md)。新增的 `./dataclean icd --cohort` 入口与原精确查询相互独立。默认清洗流程不会调用它。
