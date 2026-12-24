# 查看历史实验和还原轮次 CSV

查分直接看服务器上的 `~/datacleanagent_joint/runs/three-runs-20261223/summary/progress.md`。只查看验证规则、冻结脚本或正式 Test 结果时，也可以用原目录。历史归档将大体积的中间 CSV 存入整包，其他文件保留在原位。

## 范围和凭据

|实验|试次|登记的轮次大 CSV 数|
|---|---|---:|
|K29 1.6%|k29-1p6.r1|119|
|K29 4.7%|k29-4p7.r1|147|
|I48 1.6%|i48-1p6.r1|195|
|I48 4.7%|i48-4p7.r1|226|
|ICU5000 1.6%|icu5000-1p6.r1|203|
|ICU5000 4.7%|icu5000-4p7.r1|203|
|N18 1.6%|n18-1p6.r1|221|
|N18 4.7%|n18-4p7.r1|281|
|N18 4.7%|n18-4p7.r2|457|

合计 2,052 个。表中是预先清点数量。已完成的数量、体积和时间按每个试次的回执确认。N18 第 2 次直接复核已有整包，节省量不重复扣除旧包体积。

服务器批次目录为 `~/datacleanagent_joint/runs/three-runs-20261223/`。以下文件需要一起保留。

- `archives/<试次>.tar.gz` 和 `archives/<试次>.manifest.json` 保存整包和逐文件摘要。
- `historical-retention/<试次>/plan.json` 只记录该次允许移走的轮次大 CSV、体积和摘要。仅有此文件时不要重新执行清理。先核对进程、整包及剩余文件。
- `historical-retention/<试次>/receipt.json` 在释放后复核原目录、原始成绩和归档指纹成功时写出。`estimated_net_bytes` 按移走的文件分配块减去新增压缩包和清单所占块数估算。共享盘上同时发生的其他写入会改变剩余容量。

`pack_history.py` 是这一次归档的源程序，限定上述九次。它按实验逐个打包，拒绝链接和范围外的大 CSV，校验全部文件及成绩。只处理 `val/host/rounds/round_NNNN` 下固定允许路径内至少 1 MiB 的 CSV。每个文件移走前再次校验内容和身份，完成后核对原目录保留集合及成绩。程序不会清理源数据、模型、正式 Test 结果、报告和冻结快照。其他 15 个新工作目录由主队列按新任务规则管理。

## 只看一个轮次

在原服务器执行。脚本独立于运行队列和模型配置。示例选 N18 4.7% 第 2 次第 7 轮。第一条 Python 命令只核对回执与文件清单，打印选中数量和体积。第二条读取压缩包、核验整包及选中文件，不会落地 CSV。最后一条才会写到一个新目录。

```bash
cd ~/datacleanagent_joint
umask 077
PY=releases/rgcn-as212-val-progress-31eef904/venv/bin/python
READ=setup/three-runs-20261223/qa/legacy_retention/read_rounds.py
RC=runs/three-runs-20261223/historical-retention/n18-4p7.r2/receipt.json
"$PY" -B "$READ" "$RC" --round 7
"$PY" -B "$READ" "$RC" --round 7 --verify
"$PY" -B "$READ" "$RC" --round 7 --output runs/restore-n18-4p7-r2-round7
```

还原文件在新目录的 `run/val/host/rounds/round_0007/` 下。省略 `--round 7` 时选取该次所有已移走的 CSV。指定已存在的还原目录将被拒绝。按轮次还原节省写入空间，压缩流仍需顺序读取。还原前确认项目盘有余量，私有目录内的临床文件只留在获准存储范围内。

## 还原完整实验

使用 [主说明](../README.md) 中的 `ops_slots/unpack.py`。完整原目录在 `run/`，N18 1.6% 和 ICU5000 4.7% 首轮的已验证恢复结果另在 `recovered/`，K29 1.6% 首轮的 final 补算文件另在 `recomputed/`。查看和还原不会触发模型请求或 Test。

## 测试

项目源码内，在 `experiments/mimic_triplicates` 下生成隔离副本并运行模拟测试。使用 Python 3.11 或以上。下面的命令只处理临时目录中的合成文件。

```bash
BUILD=$(mktemp -d)
conda run -n dataclean python -B slots/prepare_slots.py "$BUILD/stage"
conda run -n dataclean env PYTHONPATH="$BUILD/stage/ops_slots:$PWD/legacy_retention" python -B -m pytest -p no:cacheprovider -q legacy_retention
```
