# Data Clean Agent

在 macOS 终端运行数据清洗实验。Agent 从训练原始表与参考表开发可重放的清洗程序。宿主在隐藏的验证参考表上评分，保留最佳轮次，并独立重放后冻结程序。正式基准使用冻结程序执行一次测试。通用新数据流程把冻结程序应用到待清洗原始表。

## 从 GitHub 恢复实验

本仓库提供 Agent、图检测与联合清洗代码、工具与技能、评分配置和通用提示词。正式数据、模型权重和嵌入由实验环境单独提供。图辅助实验的提示词和并行设置见下方「R-GCN 图检测与联合清洗」。

复现八个历史 MIMIC 基准时，从已授权的本地实验归档把对应提示词原件放回 `prompts/`。这些文件包含住院标识或训练样例细节，文件名及内容 SHA-256 由 `benchmarks/profiles.json` 的 `prompt` 和 `prompt_sha256` 指定。数据、实验产物与本机模型密钥均由 Git 忽略。

标签 `k29-1p6-rgcn-exp02` 对应该次服务器运行的可上传源码。完整源码快照和原始校验清单保存在训练服务器的 `~/datacleanagent_joint/runs/k29_mimicraw_1p6_rgcn/exp02/`。

## 启动

使用 Python 3.11、AgentScope 2.0.12 和 macOS 自带的 `sandbox-exec`。首次安装时在项目根目录创建独立环境。运行图检测时使用 `requirements-graph.txt`，其中包含基础依赖。

```sh
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements-graph.txt
```

本机已有 `.venv` 时，打开终端直接执行下面的命令。

```sh
cd /Users/mac/PycharmProjects/datacleanagent
source .venv/bin/activate
./dataclean benchmark list
./dataclean newdata --help
```

仅使用基础清洗功能时，可将安装命令中的依赖清单替换为 `requirements.txt`。项目自有 Python 代码、提示词、评分配置、SQL 和技能均随目录交付。可以把整个目录移到另一处，然后通过其绝对路径运行 `dataclean`。基准数据位置由 `--datasets-root` 指定。

## 清洗后的医学知识库接口

[统一接口](knowledge/README.md) 按需连接 [LOINC 检验](loinc_agent/README.md)、[HPO 表型](hpo_agent/README.md)、[ICD 诊断码](icd_agent/README.md) 和 [MONDO 疾病本体](mondo_agent/README.md)。查询互相独立，均不改写清洗结果。原 K29 联合映射通过 [icd-mondo](icd_mondo/README.md) 单独调用。

[后续接入计划](knowledge/接入计划.md)优先安排 RxNorm 和 UCUM，再扩展 OMOP 标准词表、UMLS 和 SNOMED CT。五项计划资源与当前可用清单分开记录。

```bash
conda activate dataclean
./dataclean knowledge list
./dataclean icd --prepare
./dataclean mondo --prepare
./dataclean knowledge check --include-remote
./dataclean icd --demo --relations
./dataclean mondo --demo --relations
```

检查使用内置公开术语，远程 LOINC 需要已有凭据。只检查本地资源时去掉 `--include-remote`。单个公开术语选择 `--online` 时会按量调用 MiniMax-M3。表格查询只支持本机知识库。

## 长任务的上下文压缩

开发阶段使用 AgentScope 2.0.12 原生上下文压缩。MiniMax M3 的上下文按 512,000 tokens 配置，估算达到 409,600 tokens 时自动压缩。框架保留最近约 10% 的上下文窗口，并用默认五项摘要记录较早的工作。单次工具结果仍限制为 4,000 tokens。

默认摘要生成失败时，框架可截断较早的对话，沿用已有摘要并保留近期消息。旧对话可能不再出现在后续请求中。工作区的 `workspace/sessions/` 保存移出的消息，按原始数据保护。该机制不能恢复已经退出的进程。

每次运行的 `run_manifest.json` 和 `run_report.json` 记录实际压缩配置，`tool_audit.jsonl` 记录压缩事件。验证评分、最佳轮次选择和冻结规则独立执行。

## 三种任务

| 任务 | 配置 | 终端入口与结果 |
| --- | --- | --- |
| MIMIC 复现 | K29、I48、N18、ICU5000，各 1.6% 和 4.7% | `benchmark run`，输出验证最佳分、冻结重放分、测试综合分、七组错误级指标和原生错误格字符串修复率 |
| 单表错误校正 | Hospital、Rayyan、Beers、Tax | `benchmark run`，在各自的 `correction` 切分上执行冻结重放，输出综合分和错误级检测、修复指标 |
| 新数据清洗 | 错误校正、综合清洗两套模板 | `newdata inspect/register/validate/apply`，用训练和验证各一对 raw/reference 学习和验证，最后向 `test/raw` 应用冻结规则并交付结果 |

从已有的外部数据目录检查 12 项配置。下面的检查只访问本机文件。

```sh
DATASETS="/Users/mac/PycharmProjects/v2_clean/datasets"
./dataclean benchmark check all --datasets-root "$DATASETS"
```

K29 两档需要只含公开开发材料的独立视图。本机若提示这两档缺少 train/validation 视图，各准备一次。这一步把公开材料写在指定数据根下，原数据集留在既有位置。

```sh
./dataclean benchmark prepare-view k29-1p6 --datasets-root "$DATASETS"
./dataclean benchmark prepare-view k29-4p7 --datasets-root "$DATASETS"
```

准备好后，按自己的顺序启动单项。例如运行 I48 1.6% 并指定输出位置：

```sh
./dataclean benchmark run i48-1p6 --datasets-root "$DATASETS" \
  --runs-dir "$HOME/dataclean-runs" --suffix tools01
```

同一后缀对应的实验目录只使用一次。`validation/host/run_report.json` 记录最佳分、冻结重放分，以及已完成验证轮次的工具和技能使用次数。`test/host/` 保存本次冻结快照对应的测试报告、结果包和 `error_metrics/`。各基准的历史提示词指纹、切分与评分口径见 [基准操作说明](benchmarks/README.md)。新数据登记、联合键和仅凭目标原始表应用冻结程序的例子见 [新数据终端说明](newdata/README.md)。

## 模型、工具与技能

公开设置在 `model_config.yaml`，默认使用 MiniMax-M3、OpenAI 兼容接口、温度 0 和种子 666。本机密钥单独存入 `model_config.local.yaml` 的 `react_planner.api_keys` 列表。该文件权限应为 `0600`，已列入 Git 忽略清单。也可通过 `DCA_MODEL_CONFIG` 指向其他独立私有 YAML，或通过 `OPENAI_API_KEYS_JSON`（JSON 字符串数组）、`OPENAI_API_BASE` 和 `MODEL_NAME` 指定当次模型。两把密钥按配置顺序用于同一模型，遇到可切换的接口错误时进行轮换。

每项基准保留原任务提示词。新版本的工具和技能由 Agent 自主选用。

- 常驻工具有 Read、Write、Edit、Glob、Grep、Bash，以及 TaskCreate、TaskGet、TaskList、TaskUpdate。任务工具可在普通运行中直接调用。
- `literature` 工具组提供 20 个本地工具，Agent 用 `reset_tools` 按需激活。4 项复用上游组件，16 项为项目自实现。代码、SQL、出处与许可证位于 [lib/literature_vendor](lib/literature_vendor/)。
- 四份 [通用清洗技能](skills/) 分别处理表内错误、跨表一致性、实体对齐和任务相关错误。AgentScope 通过 LocalSkillLoader 发现它们，Agent 用 Skill 获取正文。每次 MIMIC 复现实验从当前任务的训练数据开发 pipeline。

宿主在验证中记录 prompt 和技能指纹、每轮评分和回滚。运行中途出现模型请求问题时，运行时先按可恢复错误处理。如果终端 worker 最终失败，只有已评分的最佳快照通过独立重放后，基准才可继续测试。

## 离线验收

安装 `pytest` 后，可用小型合成表和回环模型验证三个入口、真实 macOS 沙箱、评分与最终产物。命令可在正常的本机终端执行。

```sh
DCA_LIVE_SANDBOX_TEST=1 python -m pytest -q
```


## R-GCN 图检测与联合清洗

终端子命令 `dataclean graph` 使用本项目的 Agent、四个清洗技能与工具组。每轮同时提供 Train 与 Val 两份图预测。Agent 可调用 `train_self_check()` 反复自检。宿主独立核验 Val 证据，从初始权重训练候选并按同一程序的 Val 综合分选优。K29 的提示词、资产路径、冻结预检和评分说明见 [K29 联合清洗实验](examples/k29_graph/README.md)。


### 已登记的图辅助实验

| 队列 | benchmark_profile | 切分键 | 原始表 / 目标表 | 提示词 |
| --- | --- | --- | --- | --- |
| K29 | `k29-1p6`、`k29-4p7` | hadm_id | 28 / 12 | [K29](examples/k29_graph/prompt.md) |
| ICU5000 | `icu5000-1p6`、`icu5000-4p7` | stay_id | 28 / 13 | [ICU5000](examples/icu5000_graph/prompt.md) |
| N18 | `n18-1p6`、`n18-4p7` | subject_id | 34 / 18 | [N18](examples/n18_graph/prompt.md) |
| I48 | `i48-1p6`、`i48-4p7` | subject_id | 27 / 13 | [I48](examples/i48_graph/prompt.md) |

[队列配置](graph/profiles.py)用于校验表数量、脚本预检和评分。每档还要通过数据集清单、评分清单和切分键的校验。开发阶段反馈和最终错误评分采用 `final`，Val 按综合分选优。I48 使用 `mimicraw2` 目录，按患者切分，队列表按住院记录生成。

N18 和 I48 在现有 Linux 单卡服务器上复用相同的并行参数。下面以 N18 为例。为每次新实验指定空的 `experiment_dir`，将 `project_root` 指向当前代码目录或省略，另按队列指定数据、编码器、源图、模型和专用的 `graph_cache_dir`。旧实验的配置通常包含旧代码路径，不能直接复用整个文件。

```json
{
  "benchmark_profile": "n18-4p7",
  "device": "cuda",
  "batch_size": 64,
  "inference_workers": 14,
  "adaptation_workers": 4,
  "optimize_standalone": true
}
```

推理时 14 个 CPU 进程为单卡采样，微调时用 4 个进程准备批次，按原顺序更新参数。该配置依赖 [指定的 CPU 核心](graph/parallel_detection.py)。其他机器或队列可保持两个 workers 参数的默认值 0。图结构和向量在原始输入、编码器、建图代码与配置匹配时可复用。预测另行绑定检测代码与权重，模型变化后需重新推理。

### 纯脚本交接

`dataclean graph validate` 完成选优后默认评估[受限的脚本优化](examples/k29_graph/STANDALONE_OPTIMIZATION.md)。未通过结果一致性与提速检查时保留原脚本。旧实验保持冻结时的状态。

```bash
python dataclean graph preflight-script --val-dir "$EXPERIMENT/val" --output "$EXPERIMENT/script-check"
```

此命令需要已完成且可脱离图模型重放的 Val，输出目录必须是新目录。宿主复核 Train 和 Val 的修复表、目标表、复核文件以及 Val 错误评分，再用 Train 做一次离线预检。完成后生成 `preflight_pin.json`，供服务器调度脚本核对。此命令不会预约或执行 Test。只需导出时使用 `graph export-script`。原来的 `graph test` 和 `graph run` 仍按图版冻结组合执行。
