# LOINC 检验项目对齐

清洗结束后手动启动，复用项目的 AgentScope 2.0.12 与 MiniMax-M3。输入表、上游模型和清洗分数保持不变。请先进入 datacleanagent 根目录，激活 dataclean 环境。

## 本地检查

```bash
conda activate dataclean
./dataclean loinc --help
# 仅在未准备 K29 固定清单时运行。输入路径见 main.py 的 LABS 和 DICTIONARY
python -m loinc_agent.main prepare
./dataclean loinc --all-tables T13
```

最后一条仅检查 K29 清洗后 12 张表及两张术语字典生成的只读视图，既不创建模型会话也不查外网。T13 是这份固定清单的葡萄糖项目。自有检验表可先用 `./dataclean loinc --table --labs 文件 --dictionary 字典` 生成离线索引。K29 联网查表沿用输入指纹校验。

## 对齐与知识关联

```bash
# 仅在有权向服务商发送相应汇总信息时运行。--online 会产生模型费用。
./dataclean loinc --all-tables --online --relations T13
# 复用已经锁定的批次。变量应填入已有批次的实际目录
./dataclean loinc --online --relations --reuse "$batch" T13
# 查看保存的证据。参数是打印的知识关联记录目录
python -m loinc_agent.knowledge "$knowledge_dir" T13
```

也支持旧命令 `python -u loinc_agent/agent.py --all-tables --online --relations T13`。同批可列多个编号。用 `--pilot` 选固定 30 项，`--all` 选全部检验项目，按量计费。不要把表格范围参数 `--all-tables` 当成批量运行开关。

- 默认读取项目的 `react_planner.api_key` 和 `api_keys`，按顺序去重。遇到限流、额度不足或临时服务故障时，使用下一把 Key 重试同一请求。认证或权限错误时停止。显式设置 `MINIMAX_API_KEY` 时只用该 Key。检验对齐和知识查询均固定使用 MiniMax-M3。LOINC 继续使用原 Mac 钥匙串，首次设置可用 `python loinc_agent/tools.py login`。密码不进入脚本。
- 对齐阶段使用 OpenMed mapping-loinc、AgentScope 原生任务及文件工具。临床记录留在本机，按项目查询的词条、单位和跨表汇总信息会发给 MiniMax。独立知识关联阶段只给模型标准术语及版本，提供 `query_loinc_relations`。工具调用细节在每次输出的 `index.json` 中。
- 输出在 `loinc_agent/output/`。查看 `table_runs/<批次>/export/processed.csv` 的候选编码与审核原因，完整索引见 `mapping.csv`。官方编码有效仍可能需要复核。关系查询支持已核验的候选编码，不会把待复核改成已确认。知识缓存保存在 `knowledge/relations.sqlite3`，与批次目录一起保留。
- 原始历史输出与独立对照参考表未纳入新仓库。已完成的原批次可按实际绝对路径复用。查阅[原版详细说明](REFERENCE.md)了解完整字段、旧版命令与历史评估方式。
