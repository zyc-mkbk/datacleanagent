# 使用自己的数据做清洗

在 Data Clean Agent 项目根目录、已安装项目依赖的 Python 环境中运行以下命令。`validate` 使用已配置的模型服务和项目内的四个清洗技能，`apply` 使用 macOS 沙箱重放冻结的流水线。输出目录由自己指定。

## 准备五个输入目录

| 参数 | 用途 |
| --- | --- |
| `--train-raw` 和 `--train-reference` | Agent 从原表和参考表的差异中学习规则并自查 |
| `--val-raw` | Agent 按规则生成这一批的输出表 |
| `--val-reference` | 由宿主对验证输出评分，用于选择和冻结流水线 |
| `--test-raw` | 实际需要清洗的一批原表，只执行冻结规则 |

五个目录相互独立。输入支持 UTF-8 编码的 `.csv`、`.tsv` 和各自的 `.gz` 文件，可有子目录。登记和实验目录放在数据目录以外。同一张输出表在训练参考和验证参考中应有一致的相对路径及表结构。下面用一张虚构的 `hospitals.csv` 演示。

```sh
data_root=/absolute/path/to/your/dataset
run_root=/absolute/path/to/your/runs
mkdir -p "$run_root"
inputs=(
  --train-raw "$data_root/train/raw" --train-reference "$data_root/train/reference"
  --val-raw "$data_root/val/raw" --val-reference "$data_root/val/reference"
  --test-raw "$data_root/test/raw"
)
python -m newdata inspect "${inputs[@]}"
python -m newdata templates
```

`inspect` 仅返回验证参考表的相对文件名和表头。按每张表的一行代表什么选择对齐键，填进 JSON。假设一行代表一家医院，`hospital_id` 足以对齐同家医院的预测和参考。若一行代表某医院的某个院区，则用 `["hospital_id", "campus_id"]` 联合对齐。每张参考表都要配置对齐键。

```sh
printf '%s\n' '{"hospitals.csv": ["hospital_id"]}' > "$run_root/keys.json"
python -m newdata register "${inputs[@]}" \
  --state "$run_root/registry" --name '医院名录示例' \
  --keys "$run_root/keys.json" --template correction_v1 \
  --instructions '请依据训练对照修复城市和邮编的格式，保留邮编前导零。'
```

`correction_v1` 用于原表错误校正，`comprehensive_v1` 用于筛选队列、跨表关联和生成目标表等综合任务。`templates` 展示这两类的系统提示词与用户说明示例。`--instructions-file` 可传入 UTF-8 文本文件。登记结果中的 `spec_path` 是下一步的 `--spec`。名称和配置相同时，重复登记会返回同一份配置。

## 验证与实际清洗

```sh
spec=/absolute/path/from/registration/spec.json
python -m newdata validate --spec "$spec" --validation-experiment "$run_root/val-01" && \
python -m newdata apply --spec "$spec" --validation-experiment "$run_root/val-01" \
  --test-experiment "$run_root/apply-01"
```

验证采用宿主默认的最多 20 轮和耐心值 3。宿主将能独立重放的流水线保存在 `val-01/host/reproducible_snapshot/`，并在 `val-01/host/live_freeze.json` 记录配置与快照摘要。每次验证或实际清洗使用新的实验目录。

实际清洗读取本次登记的目标原始目录，核对冻结摘要，关闭重放进程的网络访问。完成后，`apply-01/host/test_result_package/` 提供清洗后的表，`apply-01/host/run_report.json` 记录输出文件数、字节数和结构检查状态。该检查覆盖文件清单、列名、列序和每行字段数。目标数据没有参考答案，报告中的 `scored` 为 `false`，`score` 为 `null`。保留登记文件、验证实验和原路径下的 `test/raw` 即可重放，训练和验证数据可在验证完成后归档。
