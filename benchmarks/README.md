# Data Clean Agent 终端基准

在项目根目录用安装了本项目依赖的 Python 执行。将环境变量 `DATASETS` 设为外部数据集的公共根目录，其中包含 `注入错误数据集/`、`val_views/` 和 `correction/`。程序通过参数定位数据。运行结果写入每次独立的目录。

```bash
python -m benchmarks list
python -m benchmarks check all --datasets-root "$DATASETS"
python -m benchmarks run i48-1p6 --datasets-root "$DATASETS" --runs-dir "$HOME/dataclean-runs" --suffix tools01
```

`check` 逐项打印缺少的目录、输出参考表、宿主错误日志、技能或哈希不符的文件。它核对 prompt、两个 manifest 和三个切分的 keys，并逐文件核对 MIMIC 开发视图与源档位。它只检查本地文件。模型连通性、可用配额及整轮实验的分数需要实际运行来确认。

## 配置及来源

配置标识使用数据集和档位，如 `icu5000-4p7`、`tax-correction`。实际读取的 prompt 版本如下。每项的历史测试、其引用的验证实验及文件指纹见 [profiles.json](profiles.json)。

| 数据集 | 1.6% prompt | 4.7% prompt | 历史验证实验后缀 |
| --- | --- | --- | --- |
| K29 | v1 | v1 | 两档 v1 |
| I48 mimicraw2 | v5 | v5 | 两档 v1 |
| N18 | v5 | v6 | 两档 v2 |
| ICU5000 | v1 | v1 | 两档 v1 |

Hospital、Rayyan、Beers、Tax 各自保留单表校正 v1 prompt。测试阶段使用对应数据集的 `correction/raw` 及宿主侧 `correction/reference_private`。所有配置的 prompt 与原验证 manifest 的 SHA-256 相同。K29 原文取自 Git 对象 `da0bf8713`（1.6%）及 `4a06cda09`（4.7%）。提示词中提及评分器旧文件名的句子用于告知 Agent 禁止读取评分器；实际的数据路径由宿主在启动时追加的公开契约提供。评分 manifest 保留原始字节及注释，程序仅使用其评分规则。

## 独立开发视图

若 `check` 提示 MIMIC 开发视图缺失，可以从已经存在的完整外部数据集生成。以下命令只在你主动运行时复制该档的训练及验证原始表、参考表和 keys，不复制测试或注入日志。验证参考表由宿主评分器使用。复制后的 CSV 占用外部数据盘空间，已存在的目标目录会被拒绝。

```bash
python -m benchmarks prepare-view k29-1p6 --datasets-root "$DATASETS"
python -m benchmarks prepare-view k29-4p7 --datasets-root "$DATASETS"
python -m benchmarks check k29-1p6 --datasets-root "$DATASETS"
```

使用其他外部位置时，在 `prepare-view` 后传 `--dest`，并在单项 `check` 和 `run` 中用 `--view` 指定同一路径。档位间可以有相同的 keys，程序还会比对开发视图的表内容。原生注入日志、完整 gold 和私有逐 cell 差分只应交给宿主。

## 启动与结果

每次 `run` 从新的验证工作目录开始，默认最多 20 轮、耐心 3 轮、目标分 1、每轮最多 10,000 个 Agent 步骤。验证重放时限 1,800 秒，测试重放及测试综合评分时限分别为 21,600 和 28,800 秒。四个通用技能通过 AgentScope 正式加载器提供，Agent 可以按需读取技能、调用内置工具并激活文献清洗工具组。模型和采样参数由根目录的模型配置提供。

只有当前验证实验实际生成了可复现快照，宿主才对同一次运行执行一次冻结测试。相同 profile 和后缀受目录排他创建保护。若不指定后缀则使用启动时间。

`--runs-dir/<profile>/<suffix>/` 的主要产物如下。

| 相对路径 | 内容 |
| --- | --- |
| `validation/host/rounds/` | 分轮评分及反馈 |
| `validation/host/run_report.json` | 最佳验证分、冻结重放分及停止原因 |
| `validation/host/reproducible_snapshot/` | 通过重放检查的快照 |
| `test/host/run_manifest.json` | 绑定的验证实验及冻结快照 SHA-256 |
| `test/host/run_report.json` | 测试综合分及测试执行次数 |
| `test/host/test_result_package/` | 真实交付的清洗结果表 |
| `test/host/error_metrics/` | 测试集宿主侧错误级聚合报告 |

默认在成功的测试之后计算错误级指标。使用 `run ... --composite-only` 可以先完成验证与测试综合评分。也可以在错误级评分中断后对原运行重试，命令只读取当次冻结测试结果。

```bash
python -m benchmarks score i48-1p6 --datasets-root "$DATASETS" --run-dir "$HOME/dataclean-runs/i48-1p6/tools01"
```

MIMIC 错误级报告包含检测和修复 P/R/F1。跨档比较使用 `goldv29.json`，它从 gold 取正确值，采用数值感知比对及当前的键恢复/行范围处理。`goldstr` 使用字符串比较。`v29` 和 `str` 从注入日志取正确值。`oldsw`、`old` 和 `goldold` 保留历史键与行范围处理。独立的 `native_string.json` 统计 MIMIC 原生错误格的严格字符串修复率。K29、ICU5000 使用历史 reference 行号定位，I48、N18 使用原生溯源表中的事件键。原生 numeric 在历史评分器中已停用。校正类的 `correction.json` 读取宿主私有差分，分别记录修对、未动、改错、缺行与误改干净格，生成检测和修复 P/R/F1。

MIMIC 评分会在当前运行的 `test/host/` 临时建立 SQLite 索引并多次扫描测试数据。索引处理完成后自动清理。每次评分先验证 run manifest 与测试结果包的所属运行，评分全部成功后发布整套 JSON。已生成的报告可以重复查询。
