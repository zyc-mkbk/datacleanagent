# HPO 表型对齐

这个程序在清洗完成后单独运行，只写新目录。检验名称可以用 [LOINC](../loinc_agent/README.md) 对齐。已经明确的临床表型可以用 [HPO](https://obophenotype.github.io/human-phenotype-ontology/) 对齐。比如，`Glucose` 只说明检验项目。给出明确术语 `High blood sugar` 时，才有依据查找高血糖对应的 HPO 编码。两个程序都不会改动清洗表、图检测器或上游评分。

## 在 Mac 终端使用

```bash
cd /Users/mac/PycharmProjects/datacleanagent
conda activate dataclean

# 只查 JAX 公共接口，无需注册或模型密钥
./dataclean hpo --lookup --relations "High blood sugar"

# 以下命令会按量调用 MiniMax-M3。可省略名称，等终端提示后再输入
./dataclean hpo --online --relations "High blood sugar"
```

公开术语查询使用 `--lookup` 或 `--online`。两种模式都需要访问 [JAX 官方术语服务](https://ontology.jax.org/api/hp/docs/)。本次实测搜索、详情、祖先和直接上下级均可匿名访问，无需下载完整本体、部署 MCP 或配置 HPO 密钥。使用模型时沿用项目现有 MiniMax 配置。原生脚本执行需要 macOS 自带的 `sandbox-exec`。

- `--lookup` 适合检查连接、公开术语和输出格式。程序直接查词，不启动模型。
- `--online` 为每个不同的明确表型创建独立的 AgentScope 2.0.12 会话，向 MiniMax 发送公开术语、工具说明及脚本返回的公开结果。术语会话不加载 Skill。模型使用原生工具编写和执行检索、核对脚本，自主比较候选。运行记录可核对脚本和实际请求。
- `--relations` 为通过核验的编码取一层直接父项和子项。Agent 可以在对齐中先查层级，程序会用已有响应补齐缺失的方向。上下级关系只描述术语的分类，不能据此推断某位患者还有其他表现。该版本没有疾病或基因关联。
- 简单的英文术语用双引号括起。JAX 返回正式中文名时会同时显示。普通术语入口不接收中文问句、症状长句、整份病历、带单位的数值或检验代码。不要输入患者信息、姓名、医学文书或密钥。格式校验不能代替脱敏。

## 用 Agent 提取文书表型

[Skill 来源和原文件](skills/SOURCES.md) 可逐项核对。文书 Agent 使用三份上游 OpenMed Skill，分别指导文书分段、临床实体提取和语境判定。术语对齐使用独立会话，不注册 Skill。它只拿到从原文定位的表型短语，不继承病历会话。三份上游指南按原样接入，未安装 OpenMed 模型。

### 用一份完全虚构的出院小结演示

在项目根目录运行。`--online` 会使用 MiniMax-M3 并按量计费，整个演示最多 24 次对模型的 HTTP 请求。这个入口只接受代码中固定的虚构小结，不接受文件或自定义病历。

```bash
conda activate dataclean
./dataclean hpo --online --demo-note --relations
```

示例含肯定的胸痛、被否认的发热、母亲的癫痫发作以及出院提醒中可能出现的呕吐。检查输出时，预期只有胸痛进入编码核验。原来 30 项词表中没有胸痛。该预期用于验收，提取逻辑不读取预期编码。

### K29 单份小结使用 MiniMax-M3

在数据使用协议和机构许可范围内使用。请先核实主、备账号均符合 [PhysioNet 对外部服务的要求](https://physionet.org/news/post/llm-responsible-use/)。以下命令会把 Agent 读到的小结分段、待核对的表型及工具结果发送给 MiniMax-M3。多轮会话会重传上下文，按量计费。

```bash
# 仅处理已清洗的第 1 条文书，默认关闭 ICD 补查
./dataclean hpo --k29-minimax 1 --relations
```

- 仅当同次住院的编码也获准发送时，才加 `--include-icd`。该选项允许 Agent 按需读取诊断和操作的 ICD 编码及版本。是否实际读取见 `summary.json` 的 `extraction.context_tables_read`。
- 来源文件的 SHA-256 必须匹配。模型只看到分段索引及其请求的内容。ID 列和日期列留在本机。原文额外遮挡已知标识符、常见数字日期、邮箱和长号码，并保留字符位置。此步骤不能保证消除所有再识别风险。
- 仅使用项目的 `react_planner` 配置，拒绝环境变量替换和其他模型地址。遇到限流、额度不足或临时服务失败时按配置顺序切换 Key。认证失败、禁止访问、重定向或所有 Key 不可用时停止。两把 Key 共享单次运行最多 96 个模型请求的限额，包含切换重试。若需要在原预算内重试，按前一次 summary.json 中的 model_requests 扣减，例如已用 19 次时加上 --max-requests 77。每次启动都会重新提取文书。切换记录只含编号和错误类型。K29 请求的读取超时为 300 秒，长文书提取的整轮超时为 750 秒。
- 本体、定义和上下级均查本机 HPO 快照。发给 MiniMax 的信息包括模型调用工具后获得的结果。文书模式不向 JAX 发请求。 `summary.json` 中的 `jax_responses` 应为 0。证据不全、达到限额或失败时保留已完成结果。运行一次只写入一份新目录。

### K29 单份小结的离线推理

只有接入获准处理临床文书、已断开外部转发、支持 OpenAI 兼容工具调用的本地推理服务后，才使用下面的命令。`LOCAL_MODEL` 和 `LOCAL_PORT` 对应本机实际服务的名称及端口。入口不会启动模型服务。环回地址本身不能保证服务不向外转发，使用前需确认部署方式符合[数据使用要求](https://physionet.org/news/post/llm-responsible-use/)。

```bash
./dataclean hpo --k29-agent 1 --local-model "$LOCAL_MODEL" --local-port "$LOCAL_PORT" --relations
```

- 序号为清洗后 `multimodal/notes.csv` 的第几条数据，从 1 开始。每次仅处理一份，最多 96 次本地模型请求。`--k29-agent` 与 `--online` 互斥，不回退到 MiniMax 或在线 JAX。原有 `--k29-notes` 仍仅运行 30 项本地规则。
- 本机术语源为 `hpo_agent/.local/hp.obo`，从 [HPO 官方本体](https://purl.obolibrary.org/obo/hp.obo) 保存，版本 `hp/releases/2026-12-09`。文件不提交 Git。换机需在受控环境提供同一版本，入口按 `ontology.py` 中的 SHA-256 校验。仅用有效名称及精确同义词，排除过期术语、缩写标签与宽泛关联。模型脚本使用相同路径，本地代码解析请求并直接读本体。
- 宿主先分段，Agent 可按需 Read `/work/S01.txt` 或 `/work/B01.txt`，长文书的 B 组包含带 S 编号的分段。脚本也能用 `local_tables.read_csv('S01')`。文本只用于当前会话。诊断和操作两张只读表按患者及住院双键筛选，各返回至多 100 个去重 ICD 编码及其版本，缺少有效双键时不提供。它们只辅助复核，不能代替原文证据。
- 模型自行提出短语和语境，不限 30 项。逐字引文和短语必须能在已查询的分段唯一定位。肯定、否定、既往史、家族史、指令及不确定分开处理。同一短语有冲突时暂缓编码。当前没有跨时间或跨同义词的完整矛盾消解，不能将候选直接作为临床真值。

### 如何核对这轮是否读过 Skill

每个批次在 `hpo_agent/output/clinical/` 下单独保存，原始清洗表保持不变。`summary.json` 中 `extraction.registered_skills` 记录注册的文书 Skill 及其指纹，`skills_read` 汇总实际成功读到正文的 Skill。`section_reads` 代表程序返回过哪些分段，不证明模型理解了每句话。`unvisited` 和 `rejected` 分别记录未读分段和证据未通过的原因。每个表型对应的 `evidence/P*.json` 保留原文位置、语境、工具记录和术语核验信息。K29 输出不保存引文、患者 ID 或自由文本推理，全部结果仍按受限数据保护。

`mapping.csv` 按文书中归一化后的短语去重。`suggested` 表示编码建议，`excluded` 表示非本次肯定表现，`review` 和 `conflict` 需复核。没有完成核验的条目不填编码。`knowledge.json` 保存直接上下级和出处，`agent_relations` 列出模型脚本确实查询过的关系。其余由宿主补齐。只收集术语的直接分类关系，没有疾病或基因推断。`complete` 仅表示流程完成，准确性仍需人工评估。

## K29 出院小结本地试验

在项目根目录运行以下命令即可复用已核验的公开词表。这个模式不需要临床表上传，不联网，不向模型输入病历。

```bash
conda activate dataclean
./dataclean hpo --k29-notes --relations
```

只处理与 `lib/terminology/k29_context_sha256.json` 相符的 `multimodal/notes.csv`。程序按文书中的章节和语境匹配 [30 个预先指定的英文表型](notes_terms.csv)及少量词形和同义词。明确描述或主诉、出院诊断中的提及可成为候选。否定、疑似、既往史、家族史、条件性医嘱、用药段和证据不明的提及分别标记。同一文书对同一表型既有候选又有否定或疑似描述时标记冲突，留待复核。

本机公开词表放在 `hpo_agent/.local/notes_catalog/`，不纳入 Git。若在新环境复现，先单独用以下命令查固定的公开词表，再将结果目录传给本地扫描。不要将任何病历或临床索引传给查询入口。

```bash
./dataclean hpo --lookup --relations --csv hpo_agent/notes_terms.csv
# 将 PUBLIC_CATALOG 设为上一条命令打印的公开术语批次目录
./dataclean hpo --k29-notes --relations --catalog "$PUBLIC_CATALOG"
```

- `output/notes/<批次>/mapping.csv` 按术语统计。`literal_notes` 只统计英文标准名称，`notes` 包含词形及别名，`candidate` 是通过语境筛选的文书数。`term_hpo_id` 是词表编号，不代表患者有此表型。
- `local_index.csv` 只作受限环境内复核。首条数据记录的 `source_record` 为 1，`start` 从 0 起，`end` 为右开区间。用 `text[start:end]` 可在本机定位。只有提及和文书均保留为候选时填写 `hpo_id`。即使没有原文，仍按临床衍生数据保护，不外发。
- `hpo_input.csv` 按表型去重，`present` 表示全批至少有一条规则候选。这个文件只用于说明术语接口的输入格式，程序不会自动上传。`knowledge.json` 复用术语直接上下级和来源，`summary.json` 提供计数、版本指纹及文件摘要。
- 固定词表试验只识别显式术语，不从数值推断异常，不区分同次住院中多个时间点，也不保证覆盖所有否定句式。文书层面的筛查结果不能直接用作患者表型真值。

## 对一份已整理的术语清单运行

```bash
./dataclean hpo --lookup --relations --csv hpo_agent/examples.csv
```

[examples.csv](examples.csv) 只含公开示例。若已审核术语来源且需要模型自主处理，将 `--lookup` 换为 `--online`。只传入可对外查询的独立词表，不要用原始临床表。清单格式固定为三列。

| 字段 | 要求 |
| --- | --- |
| item | 唯一项目代号，例如 P01，不填患者或住院 ID。代号留在宿主侧。 |
| phenotype | 一个公开英文表型名称或同义词，例如 High blood sugar。 |
| assertion | 明确存在用 present。absent、uncertain、family_history 分别表示否定、未确定和家族史，在本机跳过。 |

同一批次中重复的阳性术语只查询一次。每行输出一条索引，重复项记录 `reused_from`。没有明确表型时，不能直接把“血糖”或一条 LOINC 编码改写成“高血糖”。普通术语入口不判断正常范围，也不抽取患者记录中的表型。文书入口独立运行。

## 如何看结果

终端打印 `hpo_agent/output/<批次>/` 路径。原始输入保留，输出默认不纳入 Git。

| 文件 | 内容 |
| --- | --- |
| mapping.csv | 每项一行。只有 suggested 填写 hpo_id。review 需要复核，unmatched 表示 Agent 未找到合适候选，skipped 表示跳过，failed 表示运行未完成。 |
| evidence/P01.json | 候选、核验过的定义、同义词、上级和下级、实际请求的网址、时间及响应 SHA-256。source 区分 agent 和 host。模型模式另存 decision、skill_read、工具调用、脚本执行状态及模型调用量。 |
| summary.json | 完整批次的执行模式、逐状态数、唯一查询数、模型请求数、JAX 响应数、关系不完整项数和映射表摘要。 |

查询只取第一页最多 10 个候选。程序要求其中仅一项与原名或同义词一致，详情返回的编号和名称一致、定义非空，祖先含表型异常分支 `HP:0000118`。模型模式还要求本轮脚本实际检索并核验该候选，模型选择与自动检查一致。即使全部通过，结果仍为建议。查不到并不证明整套本体没有对应术语。关系查询部分失败会标记 partial。接口没有提供的本体发布版本不会推测填写。

## Skill 和工具来源

- HPO 的 [review-hp-diff](https://github.com/obophenotype/human-phenotype-ontology/blob/master/.claude/skills/review-hp-diff/SKILL.md) 用于审核术语更名。当前未找到官方通用的临床表型对齐 Skill。
- 同版 OpenMed 的 [技能目录](https://github.com/maziyarpanahi/openmed/blob/d107fec6d7e741b203c2f756bfcf8e2c307a61ca/skills/README.md) 没有专门的 HPO 对齐 Skill。它提供 [HpoLinker](https://github.com/maziyarpanahi/openmed/blob/d107fec6d7e741b203c2f756bfcf8e2c307a61ca/openmed/clinical/grounding/linkers/hpo.py) 和 [本地本体加载器](https://github.com/maziyarpanahi/openmed/blob/d107fec6d7e741b203c2f756bfcf8e2c307a61ca/openmed/clinical/grounding/loaders/hpo_loader.py)，适合另备本体的离线方案。
- [AIPOCH HPO Mapper 的主脚本](https://github.com/aipoch/medical-research-skills/blob/e12621d6a3bdc8ef2def65d467bcf0590cbf761a/scientific-skills/Evidence%20Insight/rare-disease-hpo-mapper/scripts/main.py) 只内置 6 个术语。[InternScience 的按编号查询](https://github.com/InternScience/scp/blob/cea5398564032aea65a78e246d06c30ae945e03f/skills/phenotype-by-hpo-id/SKILL.md) 从已有 HPO 编号出发。两者均未作为本项目入口。
- 文书会话只启用[三份 OpenMed 原版指南](skills/SOURCES.md)。术语会话依据 [JAX 术语接口](https://ontology.jax.org/api/hp/docs/) 核对候选，术语服务和本体有[独立的使用条款](https://hpo.jax.org/app/license)。
- [HPO Agent](agent.py) 独立注册 AgentScope 原生 Read、Write、Edit、Glob、Grep、Bash 和四个任务工具。文书提取会话另行注册三个 OpenMed Skill。每个脚本只在自己的 /work 执行，无法直接读取项目、患者原表或密钥。宿主重建并限制 HTTP 请求，只接受输入原词、检索返回的编号和已核验术语的指定关系，禁用重定向。没有在清洗 Agent 上全局注册新的工具。

## 可复验范围

```bash
python -B -m pytest -p no:cacheprovider -q hpo_agent
```

测试使用合成样例和模拟模型。手动运行公开示例可验证 JAX 服务及证据保存。两类检查均不能代替真实模型在独立、经人工核验的表型清单上的准确率评估。
