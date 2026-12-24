# 按任务核验 ICD 诊断编码

本模块回答“这个公开诊断码是否符合给定的编码范围”。输入仅限编码、版本和纳排范围。主清洗 Agent 决定采纳哪些明确判断。模块不读取患者记录，不编造诊断，不根据共现关系补码，也不决定患者最终是否入组。年龄、时间窗、主诊断排序等条件仍由主程序另行处理。

## 离线查询

在项目根目录使用 dataclean Conda 环境。原有精确查询、名称检索、CSV 和单词条会话仍使用原来的入口。新增命令以 `--cohort` 开头。

```bash
conda activate dataclean
./dataclean icd --version 9 535.50
./dataclean icd --cohort prefix 9 535
./dataclean icd --cohort prefix 10 K29
./dataclean icd --cohort map 9 535.50
./dataclean icd --cohort map 10 K29.70
```

- `prefix` 展开本地版本中的有效诊断明细码，跳过分类标题。编码用字符串传递，保留前导零。前缀从完整的三位类别开始，ICD-9-CM 的 E 类从四位开始。
- `map 9` 读取 FY2018 官方正向 GEM。`map 10` 仅反查这张表的目标列。每个来源分组保留原始情景和其他候选，`reverse_hit_lines` 列出实际命中的行。不能把反查当作经过独立核实的 ICD-10-CM 到 ICD-9-CM 转换。
- 若本机已备好四个快照，无需下载。新机器先运行 `./dataclean icd --prepare` 初始化原版两本字典，再运行 `./dataclean icd --cohort prepare` 获取 CDC 的两个公开文件。也可用 `--cohort prepare --source <本机目录>` 导入这两个文件。校验失败即停止，其他新增命令不会联网补缺。快照在 `icd_agent/.local/`，不随 Git 提交。

## 来源和覆盖

正向依据采用 [CDC FY2018 诊断 GEM 目录](https://ftp.cdc.gov/pub/health_statistics/nchs/Publications/ICD10CM/2018/) 的 `2018_I9gem.txt` 和 `2018-ICD-10-CM-Codes-File.zip`。前者 SHA-256 为 `44f4079c698efa2c0a8cc159f70075cf6cf23277fdd35ae3416b2bc516652ce3`。后者提供当年有效的名称。另用项目已校验的 CMS v32 ICD-9-CM 和 CDC FY2026 初版 ICD-10-CM 核查现行类别。四个文件的来源、版本和摘要见每份请求的 `provenance`。FY2018 只代表该次发布的映射，不能覆盖所有此后新增或变化的概念。

[旧项目公开文件](https://github.com/healthylaife/MIMIC-IV-Data-Pipeline/blob/355acab29c475d70fe8a2f3e64956de6afc97fa6/utils/mappings/ICD9_to_ICD10_mapping.txt) 与用户提供的本地文件逐字节一致。仓库提交为 `355acab29c475d70fe8a2f3e64956de6afc97fa6`，文件 SHA-256 为 `6612a7b59ffe52bbbe5720a20d4b0a24261831cca8b3ecba184d5c1e6aa78e89`。未查到该文件完整的原始加工说明，不能由重合关系断言它来自某一特定年度的发布。

| 核验项目 | 旧文件 | CDC FY2018 |
|---|---:|---:|
| 原始行数 | 24,285 | 24,860 |
| 去重后的源码、目标码、flags 三元组 | 21,508 | 24,860 |
| 源码数 | 12,538，含 NKP | 14,567 |
| 共同三元组 | 21,507 | 21,507 |

官方表独有 3,353 条关系、2,030 个源码。旧表独有 `NKP / NoDx / 00000`，与无映射标志不符。旧表中 `diagnosis_code` 去掉小数点后有 2,837 行与 `icd9cm` 不一致，核对时只采用后者。旧文件只用于审计，缺失不代表排除，也不作为回退。可用 `./dataclean icd --cohort audit /path/to/ICD9_to_ICD10_mapping.txt` 重算。

[官方 flags 技术说明](https://ftp.cdc.gov/pub/health_statistics/nchs/Publications/ICD10CM/2018/GemsTechDoc_2018.pdf) 中的五位依次表示近似、无映射、组合、情景号和选择列表号。保留原字符串与原始行号。组合映射需选一个情景，并从该情景下每个选择列表各取一个码。不可把多个列表平铺后任取一码。缺少词条、缺映射、明确 NoDx 和反查无命中分别记录。

## 编码核验与采纳

示例见 [example_k29.json](example_k29.json)。只接受结构化条件，类别写成 `K29*` 或 `K29.*`，完整编码如 `K29.70` 默认精确匹配。排除条件优先。定义和候选可使用不同版本。每批最多 256 个展开后的候选。

| 判断 | 使用条件 |
|---|---|
| supported | 同版本有效明细码或唯一、非近似、非组合、目标有效且名称未变的正向映射，落在任务范围内 |
| unsupported | 同样有明确证据，但不符合给定范围 |
| review | 证据不足，有近似、多候选、组合、反查、未命中或版本变化等情形 |

`candidate_scope` 只描述候选目标字符串落入任务范围的情况。即使为 all 或 none，仍需依据 `verdict` 判定能否采纳。每轮使用一个新的审核目录。请求、采纳和冻结分别产生 `request.json`、`adoption.json`、`frozen.json`，均包含 UTC 时间、内容摘要和前序记录引用。人读版 `codes.csv` 可按行号回查 GEM，程序使用 JSON 保留类型。冻结时会重新核验词典证据。由宿主将冻结内容摘要保存到独立的受信清单，摘要可检测变更，不能替代数字签名。

```bash
./dataclean icd --cohort request val /tmp/icd-round-01 icd_agent/example_k29.json
# 复制上一步打印的摘要。这里用合成选择演示机制，不是临床入组规则。
./dataclean icd --cohort adopt val /tmp/icd-round-01 REQUEST_SHA 9:53500 9:53081
./dataclean icd --cohort freeze val /tmp/icd-round-01 ADOPTION_SHA
./dataclean icd --cohort replay /tmp/icd-round-01/frozen.json 9 535.50 --sha256 FROZEN_SHA
```

上例 535.50 返回 review。未采纳、未见、版本不符或格式异常的编码也返回 review，不能将其默认转为排除。只有明确选择的有效行才会进入冻结表。若全部待复核，宿主应保留原流程并单独报告，空规则无法冻结。

## 主清洗 Agent 可选接口

默认流程未注册新工具。宿主在独立开发或 Val 工具集中按需添加，不能把患者字段、病历或本地文件路径填入工具参数。

```python
from icd_agent.adapter import main_tools
from icd_agent.session import Consultation

job = Consultation(host_round_dir / "icd_check", phase="val")
toolkit.add_tool(main_tools(job))
# 如需独立的 ICD AgentScope 会话，改用下一行，勿同时注册两次。
# toolkit.add_tool(main_tools(job, specialist_model=approved_model))
```

默认分支调用本地固定审核逻辑，不增加模型请求。仅显式传入模型才构建独立 ICD Agent，宿主负责模型和预算。该 Agent 只能查本次绑定的公开编码证据，不能看到患者表、修改输出或采纳规则。查不到的词条留在本地。未查证据时不会把模型文字写入编码表。专用模型的自然语言回复不参与确定性判断。主 Agent 通过 `review_icd_codes(definition, candidates)` 取得结果，通过 `adopt_icd_codes(request_sha256, selected)` 选择行标识。每个目录只记录一次请求和一次采纳。新一轮重新建立独立会话。

宿主确认选用哪一轮后调用 `job.freeze(adoption_sha256)`，将生成的文件、内容摘要和选定的清洗程序一起封存。Test 只加载以下标准库模块，无需词典、AgentScope 或模型。

```python
from icd_agent.replay import FrozenRules

rules = FrozenRules(frozen_path, expected_sha256=sealed_sha)
action = rules.classify("9", "535.50")  # include / exclude / review
```

接入真实 Val 时仍需在实验分支的开发工具集中注册上述工具，将选定轮次的文件及摘要纳入冻结包，在筛选函数里明确处理 review。未改动现有主流程和分数。离线测试运行 `python -B -m pytest -p no:cacheprovider -q icd_agent/test_cohort.py`。
