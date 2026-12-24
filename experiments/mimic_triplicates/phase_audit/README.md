# 已完成轮次的时间核对

`rounds.py` 只接收已登记试次名，在服务器 app 和 ops_span 的模块路径下运行。它读取已结束轮次和检测报告的数字。已归档的试次先核对压缩包 SHA-256，再流式读取指定元数据，逐个确认摘要。无需解压结果包。正在执行的轮次计入下一次更新。

`render.py` 从聚合 JSON 生成各试次耗时表和按秒的逐轮 CSV。图检测只计本轮新运行的部分，模型推理是图检测的子项。图微调可能包括候选准备时间。未记录的历史串行检测在剩余时间中合并显示。

服务器只读导出示例，在批次目录执行。输出文件只保留耗时、用量和试次编号。

```bash
cd ~/datacleanagent_joint/setup/three-runs-20261223
PY=../../releases/rgcn-as212-val-progress-31eef904/venv/bin/python
PYTHONPATH="$PWD/app:$PWD/ops_span" "$PY" -B qa/phase/rounds.py > qa/phase/phases.json
```

用 `python -B render.py phases.json` 渲染下载的聚合文件。在本目录执行 `conda run -n dataclean python -B -m pytest -p no:cacheprovider -q checks.py` 可验证缓存去重、时钟核对、归档读取及损坏拦截。
