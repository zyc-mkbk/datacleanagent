# HPO Agent 的 Skill 来源

以下三份 SKILL.md 取自 [OpenMed](https://github.com/maziyarpanahi/openmed/tree/d107fec6d7e741b203c2f756bfcf8e2c307a61ca/skills)，固定版本为 `d107fec6d7e741b203c2f756bfcf8e2c307a61ca`。三个文件均保留上游原文，使用同目录 [Apache 2.0 许可](LICENSE) 和 [NOTICE](NOTICE)。通过 Git blob 哈希核对文件内容，并在 test_clinical.py 中验证 AgentScope 可以直接加载。

| Skill | Git blob |
| --- | --- |
| [segmenting-clinical-sections](https://github.com/maziyarpanahi/openmed/blob/d107fec6d7e741b203c2f756bfcf8e2c307a61ca/skills/segmenting-clinical-sections/SKILL.md) | `8de3882a219300384725364f70f1000bd2e5920b` |
| [extracting-clinical-entities](https://github.com/maziyarpanahi/openmed/blob/d107fec6d7e741b203c2f756bfcf8e2c307a61ca/skills/extracting-clinical-entities/SKILL.md) | `1c97181bc7e6a3551d43e797afd504f8cad8ee3d` |
| [resolving-clinical-context](https://github.com/maziyarpanahi/openmed/blob/d107fec6d7e741b203c2f756bfcf8e2c307a61ca/skills/resolving-clinical-context/SKILL.md) | `abe7e525ea81d5bf1059c7735aea7c3325f2e559` |

文书会话只注册上面三份 OpenMed 指南，术语对齐会话不注册 Skill，由模型使用原生工具编写检索和核验脚本。Agent 在 AgentScope 的 Skill 工具里按名称阅读，输出中分别记录注册、实际读取和工具运行情况。OpenMed 指南内有示例代码。项目没有自动安装其中的软件包、加载 OpenMed NER 权重或直接执行文档代码。
