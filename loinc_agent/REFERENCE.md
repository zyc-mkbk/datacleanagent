# K29 检验项目的 LOINC 对齐

> 原版实验说明。本文的历史时间戳目录、评估文件和参考价格均沿用原版本。新项目只迁移代码，原批次按实际位置引用。当前入口及配置见 [使用说明](README.md)。

这个独立 Agent 在数据清洗结束后运行，沿用 AgentScope 2.0.12 和 MiniMax-M3。默认生成检验项目的对齐建议和核验记录。可选的知识关联在对齐结果锁定之后运行。两个阶段均不修改清洗表，也不会调用上游 R-GCN。

## 从清洗后的表生成项目映射

在项目根目录进入 `dataclean` 环境。查表模式默认离线，不调用模型，不读取 API 凭据。K29 的默认输入为实验 1 输出的 `labs.csv` 和 MIMIC-IV 3.1 的 `d_labitems.csv.gz`。检验事件表只有本地编号，项目名称、标本与类别来自检验字典。

~~~bash
conda activate dataclean
python loinc_agent/agent.py --table
python loinc_agent/agent.py --table --reuse loinc_agent/output/script_only/20261216T133913319404Z
~~~

第一条 Python 命令直接从表中建立索引，无需先执行 `prepare`，也可用 `--labs` 和 `--dictionary` 指定同结构文件。新建索引不会自动填入编码。第二条复用已经保存的 K29 脚本判断，校验两份输入和固定选样的 SHA-256。输出写入新的 `output/table_exports/<UTC 时间>/`。离线建索引的 L 编号及固定样本的 T 编号仅供本批定位。跨批次应先核对输入版本，再用来源表和本地检验编号联接。

| 文件或字段 | 含义 |
|---|---|
| `mapping.csv` | 一个来源表的每个 `itemid` 一行，保留同名项目。用户表不变。按 `source_table + itemid` 联接。 |
| `processed.csv` | 只列已尝试的项目。空索引不生成此文件。 |
| `agent_status`、`proposed_code` | Agent 的原判断和建议编码。 |
| `catalog_verified` | 该编码经本轮官方检索及有效定义核验。仍需判断是否适用于本地项目。 |
| `status`、`review_reason` | 程序另行标记 `not_run` 未运行、`failed` 运行失败、`unmatched` 未找到合适候选、`review` 待复核、`suggested` 通过自动筛查的建议。 |
| `loinc_code` | 只填通过自动筛查的建议，未经人工签认。单位混用或缺失、标本含糊、方法特异性及其他信息缺口可触发复核。 |
| `summary.json`、`locked.json`、`evidence/` | 来源摘要、联接行数检查、文件校验值与逐项原始判断。校验成功仅表明输出和输入可对应。 |

### 模型可以查到什么

查表模式的首条消息只含临时编号、字典名称、标本和类别，不预填单位。脚本用 `from local_tables import read_csv` 按需请求以下只读视图，沿用原生 Write 和 Bash，不增加 Agent 工具。模型不能直接打开主机文件。

| 视图 | 返回范围 |
|---|---|
| `labs.csv` | 本项实际出现的不同单位。空值保留，未识别内容统一替换为 `[unknown]`。 |
| `d_labitems.csv` | 当前表出现的同名项目的标本、类别及当前项标记。 |
| `co_tests.csv` | 在同一住院的同一记录时刻出现、覆盖至少 20 次不同住院的前 5 个共检项目。按住院去重，只返回检验词条。共检不能证明共用标本。 |

记录 `table_reads`、成功脚本及 `views`，供核查模型实际读取过的内容。固定 30 项的原清单用于选择相同项目和核验来源。原表的患者标识、时间、数值、确切频数及历史参照均不在脚本工作区内。联网模式会将词条和脚本输出中的汇总线索发给 MiniMax，使用项目术语和候选编码查询 LOINC。涉及受限数据及其衍生信息的外部处理须先核实数据使用协议、机构授权和服务端设置。参见 [PhysioNet 的说明](https://physionet.org/news/post/llm-responsible-use/)。

### 同时接入全部清洗表

`--all-tables` 选择 K29 实验 1 结果包的 12 张清洗表。两份 MIMIC-IV 字典单独提供词条。固定样本和原始检验表校验沿用上面的清单，另 11 张表及 ICU 字典见 [校验值](k29_context_sha256.json)。程序先在本机按检验项目建立汇总，再由每个 Agent 自己写脚本选择要查询的视图。30 个项目各自使用独立的对话和工作区，同时最多运行 3 个，任一项目结束即可开始下一项。

~~~bash
# 本地核验固定 30 项的视图覆盖，不读取凭据，不调用模型
python loinc_agent/agent.py --all-tables --pilot
# 已确认新增信息的外部处理范围后，使用 MiniMax 和 LOINC，按量计费
python loinc_agent/agent.py --all-tables --pilot --online
~~~

`--all-tables` 选择表的范围，`--pilot` 选择固定 30 个检验项目。`--all` 表示全部检验项目。原有 `--table` 单表入口仍可用。续跑时保留原参数并追加 `--resume 批次目录`，离线复用使用 `--table --reuse 批次目录`。

| 新增视图 | 可查询的项目级线索 |
|---|---|
| `icu/chartevents.csv`、`d_items.csv` | 同患者、同住院、同一 ICU 停留期间，同一时刻有相同数值和非空单位的常见检验名称与字典类别。两个系统的项目编号不直接等同。 |
| `admissions.csv`、`cohort.csv`、`demographics.csv` | 住院期间、队列归属、人员可关联等标记及对应的常见检验单位。 |
| `diagnoses.csv`、`procedures.csv`、`medications.csv` | 同次住院有诊断、操作记录或检验发生在用药区间的标记和单位。诊断码、操作码、药名均不返回。 |
| `icu/icustays.csv`、`icu/inputevents.csv`、`icu/outputevents.csv` | ICU 期间、输入区间、同小时有输出记录的标记和单位。 |
| `multimodal/notes.csv` | 同次住院有文书的标记和单位。仅在本地匹配明确关联项目名的限定方法词，排除同次住院同名歧义。脚本不能读取原文。 |

新增线索要求至少 20 位不同患者且 20 次不同住院。缺失时间、缺失单位、一次观测对应多种检验等情况不作为 ICU 同值匹配证据。ICU 记录可能是同一结果的重复录入，背景关联也不能直接确定编码。空列表只表示缺少足够的汇总证据。

`output/table_checks/<时间>/coverage.json` 是本地可查内容。`output/table_runs/<时间>/settings.json` 中的 `available_views` 列出开放的视图，逐项 JSON 中的 `table_reads` 和 `scripts` 记录实际请求和脚本执行情况。三个文件分别回答可查到什么、开放了什么、具体查了什么。

### 按需查询 LOINC 知识关系

已有对齐结果时可以只运行知识关联。下面的示例复用 K29 的一次对齐结果，指定 T13 和 T30。将批次路径换成自己的输出目录即可。

~~~bash
conda activate dataclean
batch=loinc_agent/output/table_runs/20261217T082219471015Z
python loinc_agent/agent.py --online --relations --reuse "$batch" T13 T30
~~~

使用 `--online` 会调用 MiniMax，按量计费。需要在新的一轮对齐后自动接着查知识时，在原来的 `--all-tables --pilot --online` 命令后加 `--relations`。如果知识查询中断，使用上面的 `--reuse` 命令指定未完成的项目即可，无需重复对齐。

1. 主程序检查已锁定的映射和官方核验记录。没有有效候选编码的项目跳过查询。`review` 只查询候选编码的知识，保留待复核状态。相同版本和编码在本批只建立一个查询会话。
2. 关系阶段开启独立会话，给模型提供标准编码、官方名称、术语版本和一个只读工具 `query_loinc_relations`。不传入患者记录、本地项目编号、对齐理由或参考答案。模型负责选关系，程序只保存由官方响应解析出的关系。
3. `output/knowledge/relations.sqlite3` 按术语版本、查询对象、关系种类、待核验组合和页码缓存结果。每次运行只在 `output/knowledge/<时间>/index.json` 中保存项目索引、查询记录和缓存引用。迁移时保留两者的相对位置。缓存命中可节省 LOINC 请求，再次启动在线会话仍会有模型费用。

| 工具参数 | 用法 |
|---|---|
| `relations` | 选择检测成分 `component`、标本系统 `system`、测量属性 `property`、时间 `time`、量表 `scale`、方法 `method`、类别 `category`、上级 `parent`、下级 `child` 或组合成员 `member_of_panel`。 |
| `part_code` | 仅可用本次根术语直接返回的 LP 编码继续查一层上下级。 |
| `panel_code` | 仅在 `member_of_panel` 时提供。按指定组合核验成员关系，不能据此推断患者做过整套检查。 |
| `page` | 从 0 开始，每类每页最多 10 条。根据 `more` 选择是否继续，单次会话最多调用工具 6 次。 |

关系来自官方 [CodeSystem 查询](https://loinc.org/kb/api/fhir/codesystem/) 和 [Questionnaire 组合定义](https://loinc.org/kb/api/fhir/questionnaire/)。层级上级与检验组合分开记录。每页包含来源网址、版本和获取时间。空结果只表示当前查询未检出关系，查询失败单独记录。工具不会枚举整个 LOINC，也不会依据模型描述自行生成关系。

下面的命令从缓存读取一个项目，不联网、不计费。将路径换成上一步打印的知识关联目录。

~~~bash
python loinc_agent/knowledge.py loinc_agent/output/knowledge/20261217T091704246892Z T13
~~~

### 本地输入对照

本次 30 项离线验证与旧 MiniMax 批次独立。已保存的[逐项结果](output/k29_table_20261217/comparison/逐项对照.csv)中，旧 Agent 候选与本地向量排序列分开。以下复核使用本机已经缓存的 Qwen3-Embedding-0.6B、PyTorch 和 Transformers，不自动下载。最后一步才读取历史参照。输出目录必须为新目录。

~~~bash
out=loinc_agent/output/local_recheck
python loinc_agent/mapping.py loinc_agent/output/script_only/20261216T133913319404Z "$out/baseline"
python loinc_agent/local_context_check.py "$out/local_rank"
python loinc_agent/check_table_local.py "$out/local_rank" "$out/sandbox_checks.json"
python loinc_agent/context_report.py "$out"
~~~

候选取自首轮锁定的 LOINC Search 记录，只保留 ACTIVE 编码。使用同一个本地模型和同一组候选，比较原摘要、摘要加最多 8 个数值及单位样本、摘要加共检名称。抽样重复 5 次。只保存排名、核查摘要及校验值。用于排序的原始检验值、提示和向量均不写入结果包。固定脚本沙箱测试独立检查可访问范围，未由模型自主生成脚本。历史参照的版本差异见文末。

## 使用方法

在项目根目录使用已有的 Conda 环境。新设备可用 `conda env create -f loinc_agent/environment.yml` 创建环境。脚本执行需要 macOS 的 `sandbox-exec`。

~~~bash
conda activate dataclean
python loinc_agent/agent.py demo
~~~

`demo` 使用合成的尿糖项目，`demo-ambiguous` 使用缺少标本和单位的合成葡萄糖项目。两者都会访问真实模型和术语接口，产生调用费用。已有固定选样时，可按需运行单项、多个项目或整批 30 项。

~~~bash
python loinc_agent/agent.py T13 T14
python loinc_agent/agent.py --pilot
~~~

[agent.py](agent.py) 是统一入口。[script_agent.py](script_agent.py) 兼容原来的命令。旧参数 `--workspace` 仍可传入，所有运行均启用隔离工作区。每次创建 `output/script_only/<UTC 时间>/`，最多同时处理三个项目。已锁定的首轮结果不受影响。

## 配置及选样

- `login` 只需配置一次。本机用户名存于忽略提交的 `.local/username`，密码由 macOS 提示输入并保存在钥匙串的 `v2-clean.loinc-agent` 项中。也能同时使用 `LOINC_USERNAME` 和 `LOINC_PASSWORD` 环境变量。[官方认证说明](https://loinc.org/kb/api/auth)
- MiniMax 优先读取 `MINIMAX_API_KEY`，否则从父目录中已存在的 `model_config.local.yaml` 读取 `react_planner` 配置。只使用 `https://api.minimaxi.com/v1`。OpenAI SDK 只负责兼容协议。
- `prepare` 在本地按频次挑选 10 个常见单一单位项目、5 对同名异标本或类别项目、5 个单位写法混用项目和 5 个空单位项目。记录数相同按项目编号排序，同名对按较少见一项的频次排序。输入为 K29 1.6% 历史实验 1 的 `labs.csv` 与 MIMIC-IV 3.1 的 `d_labitems.csv.gz`，位置见 `main.py` 顶部。固定清单见 `output/selection.json`。

首次配置时，使用 `python loinc_agent/tools.py login` 登录并执行 `python loinc_agent/main.py prepare`。已经有固定清单和账号时不用重复。重新选样前会检查原有清单，读取时校验 SHA-256。未完成首次批量运行的机器使用 `output/selection.sha256`，已有首轮存档时以 `output/pilot/run.json` 为准。

## Agent 如何使用 LOINC

实体对齐阶段仅注册 AgentScope 原生工具。每次向模型发送请求前，程序检查工具名称是否在允许列表中。原有三个专用工具及其注册逻辑已移除。新增加的关系工具仅在对齐结束后的独立会话中开放。

| 操作 | 实现 |
|---|---|
| 查阅映射规则 | 通过 Skill 阅读 [OpenMed mapping-loinc](https://github.com/maziyarpanahi/openmed/blob/d107fec6d7e741b203c2f756bfcf8e2c307a61ca/skills/mapping-loinc/SKILL.md)。保留上游原文和许可文件。 |
| 获取上下文 | 原摘要模式读取只读的 `/work/item.json` 和 `/work/context.json`。查表模式只有 `item.json` 和上文的本地只读视图。 |
| 编写和执行代码 | Write、Edit、Bash。在 `/work` 写入 Python 脚本，使用 `python filename.py` 执行。可用 Glob 和 Grep 检索工作区。 |
| 跟踪任务和提交结果 | 可用 TaskCreate、TaskList、TaskGet、TaskUpdate。GenerateStructuredOutput 提交建议。 |

每个项目独立维护工作区、对话和查询缓存。模型可见临时编号、通用名称、标本、类别、单位和汇总线索。上下文包括同名项目的标本和类别、单位缺失提示、共检类别等。用住院号和时间做的共现统计只在本机计算，不能证明多个检验使用同一标本。真实项目编号、患者记录、时间、具体频数、既有映射和答案不会放进工作区。

[工作区](workspace.py)限制草稿最多 16 个，每个最多 64 KiB。[脚本执行器](script_workspace.py)只运行已保存的 Python 脚本，支持标准库与受限的 `requests.get(url, params=...)` 接口。脚本选择端点、组织检索和解析结果，宿主检查参数、代办认证、缓存响应并独立核验。脚本无法直接联网或读取账号。无法建立沙箱时禁止在主机直接执行。

对齐阶段可访问 LOINC [Search API](https://loinc.org/kb/api/search-api)、FHIR `$expand`、`$lookup` 和 `$validate-code`。检索词限当前项目名称或名称加标本。核验限本项检索返回的数字编码。宿主固定 `$lookup` 版本。对齐后的关系查询单独处理 [LOINC 的父子关系](https://loinc.org/kb/api/fhir/codesystem)。

## 读取脚本版输出

查看 `settings.json` 和各项目 JSON。字段 `tools` 记录模型实际收到的工具，`calls` 记录调用结果，`scripts` 记录脚本摘要和退出码，`api` 记录请求、拒绝和缓存。只有合成演示保留脚本正文。K29 不保存脚本正文或命令输出。脚本运行成功、官方查询成功、映射正确是三项独立的判断。

`decision` 保留模型建议，`verified_code` 仅表示建议编码已通过本项检索和官方有效性核对。没有收到结构化答复时，`decision` 为空并记录失败原因。每项至少需要一次脚本成功退出和一次通过检查的官方响应，缺失时命令会报告失败。

## 严格复核和首轮存档

`main.py smoke` 使用合成歧义样例。`main.py run` 沿用首轮的串行、断点续跑和锁定规则。两者使用相同的脚本 Agent。严格模式要求打开 OpenMed，歧义项必须通过 Read 明确补查上下文。程序还会检查标本、编码有效性及未解决的信息缺口。已锁定的首轮使用当时的实验协议，保留原记录。需要新跑一轮时使用 `agent.py --pilot`。

已有首轮结果可执行 `python loinc_agent/report.py` 离线校验。程序指纹不匹配的未完成旧批次不能直接续跑。历史实验目录里的复现脚本若要求源码哈希完全相同，应使用原实验版本的源码，不要重写原始指纹。

- `report.py` 离线校验 30 项并生成 SHA-256 清单。项目未齐或仍有执行失败时不锁定。锁定后重复执行只校验文件。校验值用于发现文件变更，编码正确性还需另行评估。
- `postcheck.py` 先检查锁定清单，再对已匹配的项目复查。原检索若只用了带标本的词，就向官方补查通用检验名。对于标注为 Blood 且选用全血编码的项目，检查是否遗漏同成分、同测量属性、同时段及同量表的血清或血浆候选。对首轮没有候选的两个项目另用研究者指定的近义词补查。补查结果另存，不改变首轮输出。

## 离线测试

~~~bash
python -B -m pytest -p no:cacheprovider -q loinc_agent
~~~

测试使用合成项目及模拟的模型和术语服务。系统不支持隔离执行时，依赖真实 macOS 沙箱的测试会跳过。

## 如何读结果

首轮试验输出保存在 `output/pilot/`，默认不提交到 Git。请按项目数据权限保留在本机。

| 文件 | 用途 |
|---|---|
| `mapping.csv` | 全部 30 项。仅“匹配”状态保留正式编码和名称，“未采纳的模型建议”供核对。 |
| `review.csv` | 未保留正式编码的项目及原因。 |
| `candidates.csv` | 检索词、候选次序、核对标记与六个定义字段。未经 FHIR 核对的定义字段留空。 |
| `calls.csv` | 逐项列出 Skill、工具调用、模型请求、官方请求、缓存、耗时和估算费用。 |
| `evidence/Txx.json` | 每项的原始建议、检索候选、官方核对结果、补查依据和程序最终判断。 |
| `attempts/` | 重试前的失败记录。 |
| `summary.json`、`locked.json` | 含重试的首轮汇总与文件校验值。 |
| `audit/unqualified.json` | 锁定后单独补查的候选和标本风险。 |
| `audit/comparison.csv`、`audit/reference_definitions.json` | 公开表逐项比较、标准定义复查和额外请求。 |

如需对照实验，锁定后将 [MIT-LCP 指定版本 CSV](https://github.com/MIT-LCP/mimic-code/blob/33b7cf4e898c1142625f2dd0febb9ad1190ce1db/mimic-iv/mapping/d_labitems_to_loinc.csv) 放在 `loinc_agent/.local/mit-lcp-33b7cf4.csv`，再运行 `postcheck.py`。该独立评估文件须单独准备。程序检查文件 SHA-256 值，按项目编号、名称、标本和类别共同核对，排除空编码及置信度明确为零的来源，保留未填置信度的标记。公开表基于 MIMIC-IV v2.0，本次字典为 v3.1。只有锁定后的独立核查读取它。

[LOINC 标本定义](https://loinc.org/kb/users-guide/major-parts-of-a-loinc-term/system)区分全血、血清和血浆。仅有 Blood 不能消除这些歧义。证据不足时保留候选供复核。检索无合适候选与接口失败分别记录。检索范围有限，未找到合适候选不能推断整个 LOINC 没有对应编码。

费用采用 [MiniMax-M3 标准价格](https://platform.minimaxi.com/docs/guides/pricing-paygo)估算，每百万 token 普通输入 2.10 元、缓存读取 0.42 元、输出 8.40 元。真实账单取决于账号套餐。首轮统计单列模型请求和术语库请求，不计公开探针与合成联调。逐项表只列最后一次尝试，汇总包含已保存的重试成本。

本轮只评估工作流的可用性。分层抽样与复核率不能用于推断总体准确率。程序不回写业务表。
