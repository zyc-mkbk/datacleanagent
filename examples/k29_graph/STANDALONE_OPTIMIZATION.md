# Val 结束后的纯脚本优化

新的图辅助 Val 默认启用这一步。需要沿用原行为时，在 Val 配置中设置 `"optimize_standalone": false`。现有实验、选优轮次、图权重和图版冻结包都保持原样。

## 运行顺序

1. Val 选优、冻结重放和诊断结束，关闭原来的开发 Agent。只有验证成功、无图重放表格一致且尚未预约 Test 的实验才进入优化。
2. 宿主检查提交清单里的全部 Python 文件，包括被入口脚本导入的模块。第一版只接受在本地行号列表中排除当前行后取前一或两项的固定写法。若代码只判断非空并使用首项，也可以提前终止扫描。整组计数、投票、去重或其它用途不会截断。
3. 有候选时，另开一次无工具的 AgentScope 对话，沿用当前模型配置。提示词见 [pipeline_optimizer.py](../../agent/pipeline_optimizer.py)。只发送候选编号、行号、用途、查找方式和数量限制。模型只能选编号或跳过。宿主根据原代码生成副本，保持筛选条件、证据顺序和关联字段。没有候选就不调用模型。
4. 对原版和候选各执行三次无图 Train、Val 重放，交替安排先后顺序。修复表和目标表的相对文件名及 CSV 字节必须与最佳轮最终重放一致。复核记录与无图原版逐字节比较，因为有图版的触发原因可能包含图报警。比较范围包括证据和记录顺序。
5. 计时覆盖两个切分的修复和转换，包含子进程启动，排除宿主校验、评分和模型耗时。三次合计耗时的中位数必须下降。耗时降幅不足 5% 时，所有涉及的查找方式还需通过独立的 4,096 行合成大分组检查，输出一致且查找加速至少 10 倍。合成检查只反映局部操作，不能推算正式 Test 耗时。
6. 模型超时、无效响应、规则不适用、重放异常、输出差异或性能不达标时使用原件。模型决策时限 120 秒，成对重放总时限沿用 replay_timeout_seconds。已通过的版本在导出前发现损坏时停止交付，避免无声替换已确定的版本。

## 产物与交接

- 验证报告的 script_optimization 字段记录状态、候选数、修改位置、代码哈希、匹配摘要、计时和采用依据。PENDING 表示尚未完成，ORIGINAL 表示保留原件，ADOPTED 表示已采用。
- 原件始终保存在 val/host/reproducible_snapshot/pipeline。仅通过检查的副本保存在 val/host/optimized_pipeline。
- 导出命令读取已结束的 Val，不重新调用模型，也不会预约或运行 Test。输出目录必须尚不存在且位于 Val 目录之外。

```bash
conda run -n dataclean python dataclean graph export-script \
  --val-dir "$EXPERIMENT/val" --output "$EXPERIMENT/script"
```

需要完整预检时，可单独执行以下命令。命令会自行导出脚本，请提供新的输出目录。

```bash
conda run -n dataclean python dataclean graph preflight-script \
  --val-dir "$EXPERIMENT/val" --output "$EXPERIMENT/script-check"
```

服务器作业可从 [workflow.graph_script_preflight](../../workflow/graph_script_preflight.py) 导入 `offline`、`prepare` 和 `verify_preflight`。宿主按队列配置核对原表和目标表。它会在导出时根据冻结原件和批准的编号重新构建副本，并在预检中核对已采用版本的脚本哈希及各切分复核记录的哈希。`offline.json` 记录原件和选定脚本的哈希。`preflight_pin.json` 绑定本次脚本、清单和预检凭据。正式 Test 的一次性预约、启动和 final 评分由服务器调度作业负责。

旧的图版 graph run 和 graph test 仍使用原始图模型与脚本组合。正在运行的作业和已冻结的历史记录不自动切换。通过有限切分的逐字节比对不能证明任意输入上都等价，因此没有开放任意代码改写。
