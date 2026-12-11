# Dedupe 候选分块组件

此目录收录 Dedupe **v3.0.3** 的两个阻塞谓词。固定提交为 `c738749049f4c0e79339afbd6eee4c5ac09eac5c`，许可证为 MIT，完整文本和版权声明位于 [DEDUPE-LICENSE](DEDUPE-LICENSE)。

| 文件 | 固定上游地址 | 完整上游文件 SHA-256 |
| --- | --- | --- |
| predicate_functions.py | [上游源码](https://raw.githubusercontent.com/dedupeio/dedupe/c738749049f4c0e79339afbd6eee4c5ac09eac5c/dedupe/predicate_functions.py) | `256fee52d0aa289996b3b3f82bb56f598b6d368b70adf635005992e1fa2de8e4` |
| LICENSE | [上游许可证](https://raw.githubusercontent.com/dedupeio/dedupe/c738749049f4c0e79339afbd6eee4c5ac09eac5c/LICENSE) | `b56e9035c9831249ff8684b87f5875be815fbdfe5527430beeb9a8baaec6a82b` |

[dedupe_predicates.py](dedupe_predicates.py) 逐字保留上游的 `words`、`tokenFieldPredicate` 和 `fingerprint` 定义，只导入这三个定义所需的标准库。前一个谓词提取名称中的词，后一个谓词将空格分隔的词排序拼接，对同一名称的不同词序产生相同的候选键。

项目调用这两个原作组件进行候选召回，另外自行执行名称 Unicode 归一化、中文相邻字分块、规范编码体系匹配及单位证据检查。每个候选返回触发它的分块规则。这里覆盖的是原作的两个函数；上游主动学习分类、训练和聚类均不在此工具的运行范围。
