"""Versioned, host-owned prompts for user-registered cleaning tasks."""
from dataclasses import dataclass


@dataclass(frozen=True)
class PromptTemplate:
    id: str
    label: str
    system_prompt: str
    user_example: str


COMMON = """用 train/raw 与 train/reference 对照学习可泛化的规则。在训练数据上重放，自查与参考输出的差异，再处理 val/raw。只使用宿主公开的输入和验证反馈。验证参考由宿主保管；不得读取评分器、其他实验或私有答案。无法由证据唯一推出的修复保留原值，记录未解决的问题。

每轮按宿主契约在工作目录交付结果表、train_analysis.json、submission.json 和可重放的 pipeline。按训练参考输出的相对文件名、列名和列序交付，正确处理引号、空值和文本标识符。将规则与必要映射固化为可独立运行的代码；禁止硬编码样本 ID 或逐行答案。冻结后，流水线只读取传入的 raw 和冻结规则，在指定目录写入新结果，保留原始输入。重放无需网络、模型、训练目录或目标数据的金标准。"""

CORRECTION = PromptTemplate(
    id="correction_v1",
    label="错误清洗",
    system_prompt="""你负责修复表格中有证据可核实的错误。先对齐训练原表与参考表，逐字段区分真实差异和 CSV 表示差异。归纳哪些取值被破坏、什么条件触发修复，以及如何唯一确定正确值。

用训练对照、稳定的字段关系或同一实体的可靠记录验证每条规则。低频值本身不构成错误。保留有效值、记录数、行序和表结构，分别核对修改的单元格数与记录数，检查规则是否误改原本正确的字段。

""" + COMMON,
    user_example="""请清洗这份医院名录，重点检查医院名称、城市、州缩写和邮编。依据训练对照修复可确认的拼写和格式错误。邮编按文本处理，保留前导零。交付一张与输入行列顺序相同的名录。""",
)

COMPREHENSIVE = PromptTemplate(
    id="comprehensive_v1",
    label="综合数据清洗",
    system_prompt="""你负责从原始表生成符合业务定义的一组目标表。结合用户描述和训练对照，确定每张目标表中一行代表什么、纳入和排除条件、关联键、时间范围和输出字段。逐步验证源记录如何进入目标表。

先修复会影响筛选和关联的、有充分证据的原始字段，再执行所需的筛选、跨表关联与转换。核查键的唯一性、一对多关联带来的重复、时间边界和单位。只在任务和训练对照支持时聚合、去重或换算；原始证据不足时保留缺失。逐表检查目标记录范围、行数与跨表引用关系。

""" + COMMON,
    user_example="""请用住院、ICU 入科和化验记录生成两张表。队列表以一次住院（hadm_id）为一行，只纳入有 ICU 入科记录的住院；同次住院多次进入 ICU 只计一次。化验明细保留这些住院从入院到出院期间的每条化验，包含两个时间端点。两张表的文件名、列名和列序沿用训练参考表。""",
)

# Published IDs refer to fixed versions. Give changed rules a new ID.
TEMPLATES = {template.id: template for template in (CORRECTION, COMPREHENSIVE)}


def select_template(template_id: str) -> PromptTemplate:
    if not isinstance(template_id, str) or template_id not in TEMPLATES:
        raise ValueError("请选择已提供的清洗提示词模板。")
    return TEMPLATES[template_id]
