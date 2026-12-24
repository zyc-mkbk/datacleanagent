# 清洗后的医学知识库接口

同一份清洗结果可以单独使用一个或多个资源。表格读取只负责提取指定术语，知识库负责检索并保留来源。所有结果另存，不回写临床表，不调整清洗结果或评分。

| 接口 | 直接输入 | 可选信息 | 数据来源 |
| --- | --- | --- | --- |
| [ICD](../icd_agent/README.md) | 美国诊断编码、英文名称 | 所属 ICD-10-CM 三位分类 | 本机 NLM/CMS 与 CDC 码表 |
| [MONDO](../mondo_agent/README.md) | 疾病名、精确同义词、MONDO ID | 父类、子类、同义词和外部编号 | 本机 MONDO 本体 |
| [HPO](../hpo_agent/README.md) | 明确的表型名称、HP 编号 | 直接上下级 | 本机 HPO 本体 |
| [LOINC](../loinc_agent/README.md) | 公开的检验名、LOINC 编码 | 查码时返回属性，按名称搜索返回候选 | LOINC 官方 Search API 与 FHIR，需要原有账号 |

[查看本机接口验证及论文方法建议表述](接口验证说明.md)

## 计划接入的知识库

第一批计划接入 **RxNorm** 和 **UCUM**，分别处理药品和计量单位。第二批用 **OMOP 标准词表** 和 **UMLS** 查询跨库映射与同义概念。**SNOMED CT** 在核实许可后用于查询临床术语层级。

[接入计划与验收示例](接入计划.md)列出了各库的输入、输出、官方接口和账号要求。上述五项尚未注册，`knowledge list` 和 `knowledge check` 仍只展示已接入的资源。

## 四个独立的 Agent

每个目录的 `agent.py` 都创建自己的 AgentScope `Agent`，设置提示词、工具、Skill 和会话。各自的 `connector.py` 处理单库检索。任意一个 Agent 都可以在另外三个目录缺席时运行。

| 入口 | 任务 | Skill |
| --- | --- | --- |
| [ICD](../icd_agent/agent.py) | 核对已有的美国诊断编码及版本 | `coding-icd10` |
| [MONDO](../mondo_agent/agent.py) | 查询疾病概念、同义词和上下级关系 | 直接使用本体 |
| [HPO](../hpo_agent/agent.py) | 查询表型。文书提取另有专用入口 | 文书提取时加载分段、实体提取、语境判断三个 Skill |
| [LOINC](../loinc_agent/agent.py) | 查询检验术语。另支持清洗后表格对齐 | `mapping-loinc` |

`knowledge` 按名称加载选中的入口，负责请求预算、只读查询视图、证据核对和结果保存。`lib/terminology` 提供公共的 MiniMax-M3 客户端配置、隔离工作区和审计函数。每次单库查询新建会话和工作区，不共享历史消息或脚本。`icd-mondo` 是单独的联合查询命令。只复制某一个目录时仍需保留公共代码、项目配置和对应的知识库文件或访问凭据。

以下命令各启动一次独立 Agent，使用公开示例。加 `--online` 会调用 MiniMax 并按量计费。只查词条可以去掉该选项，LOINC 仍需连接官方服务。

```bash
./dataclean icd --demo --online --relations
./dataclean mondo --demo --online --relations
./dataclean knowledge hpo --demo --online --relations
./dataclean knowledge loinc --demo --online --relations
```

## 一次验证已接入的资源

```bash
cd /Users/mac/PycharmProjects/datacleanagent
conda activate dataclean
./dataclean knowledge list
./dataclean knowledge check
./dataclean knowledge check --include-remote
```

`list` 只列出已注册资源。`check` 通过 AgentScope 的 FunctionTool 实际调用各本地知识源，远程源标为 skipped。加 `--include-remote` 后用公开编码查询 LOINC，凭据由主机从原配置或钥匙串读取。检查过程不需要模型推理，不能输入临床数据。只有实际返回单一条目、编号、名称、版本、来源时才标记 connected。某个资源失败时其他资源继续检查。结果见 `knowledge/output/check/<批次>/summary.json`。这些记录证明相应查询链路可用，无法据此判断临床映射准确率。

## 独立查询

```bash
./dataclean icd --version 10 I49.01 --relations
./dataclean mondo 'ventricular fibrillation' --relations
./dataclean knowledge hpo HP:0001943 --relations
./dataclean knowledge loinc 2345-7 --relations
```

ICD 和 MONDO 也可使用 `./dataclean knowledge icd` 和 `./dataclean knowledge mondo`。原本的 LOINC、HPO 专项 Agent 入口不变。首次使用请按各模块说明准备本地文件或账号。单个公开术语可加 `--online` 让 MiniMax-M3 在独立会话中编写脚本执行查询，沿用项目的 AgentScope 2.0.12、原生工具、隔离工作区与双 Key 切换。每次默认最多 8 次模型请求，包含重试，可用 `--max-requests` 设置为 1 至 16。日志区分实际执行、Skill 阅读和结果核验。只查询术语时无需启用模型。

## 数据源适配

```bash
# 已有编码和编码版本两列的表
./dataclean icd --csv diagnoses.csv --column icd_code --version-column icd_version
# eICU 诊断表里的多值编码列
./dataclean icd --csv diagnosis.csv.gz --column icd9code --split ','
# 同一张 eICU 表里的层级诊断名称列，直接查询 MONDO
./dataclean mondo --csv diagnosis.csv.gz --column diagnosisstring --leaf '|' --relations
```

替换为实际文件路径。CSV 或 CSV.GZ 使用 UTF-8，字段名可自定。程序只把指定列的术语及可选的版本交给本地查询模块，不使用患者 ID。依照[官方 eICU 诊断表说明](https://eicu.mit.edu/eicutables/diagnosis/)，`diagnosisstring` 为层级路径，取末段仅作为检索输入。不能根据编码列的名字断定全部内容使用同一版本，也不会把术语检索命中当作跨库等价。文件模式禁止外部模型及远程知识服务。

输入按查询词和可选版本去重。每批 `summary.json` 记录输入行数和连接方式，`results.jsonl` 记录各次查询的内容、来源和返回项。found 表示查得一个明确的词典条目，candidates 表示需要判别，not_found 表示本次没有返回候选。输出沿用源数据的访问限制，本地文件及输出不提交 Git。

## 在另一个 Agent 中复用

```python
from agentscope.tool import Toolkit
from knowledge import Resource
from knowledge.tools import as_tool

icd = Resource("icd", version="10")
mondo = Resource("mondo")
toolkit = Toolkit(tools=[
    as_tool(icd, "I49.01"),
    as_tool(mondo, "ventricular fibrillation", relations=True),
])
```

宿主可以只选其中一个工具，也可以为不同知识库各注册一个。每次只绑定允许查询的术语，模型不能改写绑定内容。确定性程序可直接 `await mondo.query("MONDO:0000190", relations=True)`。临床数据可使用何种外部服务应依据数据协议先行核实。

## 怎样接入新库

为新资源提供 `source` 和 `version`，实现异步 `find(term)` 返回含 `id`、`name`、`match` 的字典列表。只有候选证据时用 `match="candidate"`，精确依据可用 identifier、label 或 exact_synonym。若提供知识关系，再实现异步 `related(entry)` 返回字典。

用 `knowledge.register("example", Provider, demo="公开示例")` 在调用进程中注册。要让命令行自动加载，在 [knowledge/__init__.py](__init__.py) 与现有注册项并列加入模块引用。默认按远程资源处理，只有完全离线的查词实现才标为 `remote=False`。随后复用同一条 check 命令。

如果还需要独立的模型会话，注册时增加 `agent_module="example_agent.agent"`。该模块提供 `build_query_agent(ws)` 创建本库的 AgentScope Agent，并用 `QUERY_SKILLS` 列出本次查词需要核验的 Skill 路径。纯词典查询无需创建模型会话。
