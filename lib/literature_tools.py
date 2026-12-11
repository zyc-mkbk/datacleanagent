"""AgentScope tools for bounded, local checks on authorized CSV files."""
from __future__ import annotations

import csv
import inspect
import io
import json
import os
from pathlib import Path
import stat
from typing import Callable, get_type_hints

from agentscope.message import TextBlock, ToolResultState
from agentscope.permission import PermissionBehavior, PermissionDecision
from agentscope.tool import ToolBase, ToolChunk, ToolGroup
from pydantic import ConfigDict, Field, ValidationError, create_model

from lib import literature_clinical, literature_edits, literature_matching, literature_quality


MAX_BYTES = 2 * 1024 * 1024
MAX_ROWS = 5000
MAX_CELLS = 100_000
MODULES = (literature_matching, literature_quality, literature_clinical, literature_edits)


def _read_table(name: str, roots: tuple[Path, ...]) -> list[dict[str, str]]:
    """Open a regular file through an allowed directory descriptor; never follow a replaced link."""
    path = (roots[0] / name).resolve(strict=True)
    root = next((r for r in roots if path.is_relative_to(r)), None)
    if root is None or path.suffix.lower() != ".csv":
        raise ValueError("只接受工作目录或宿主公开数据目录内的 CSV")
    parts = path.relative_to(root).parts
    if not parts:
        raise ValueError("请选择 CSV 文件")
    flags = os.O_RDONLY | os.O_NOFOLLOW
    directory = os.open(root, flags | os.O_DIRECTORY)
    try:
        for part in parts[:-1]:
            child = os.open(part, flags | os.O_DIRECTORY, dir_fd=directory)
            os.close(directory)
            directory = child
        fd = os.open(parts[-1], flags | os.O_NONBLOCK, dir_fd=directory)
    finally:
        os.close(directory)
    with os.fdopen(fd, "rb") as handle:
        info = os.fstat(handle.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_size > MAX_BYTES:
            raise ValueError("单个工具输入须为不超过 2 MiB 的普通 CSV，可先按任务选择子表")
        content = handle.read(MAX_BYTES + 1)
    if len(content) > MAX_BYTES:
        raise ValueError("CSV 超过 2 MiB")
    reader = csv.reader(io.StringIO(content.decode("utf-8-sig"), newline=""), strict=True)
    columns = next(reader, [])
    if not columns or not all(columns) or len(set(columns)) != len(columns):
        raise ValueError("CSV 需要非空、无重复的表头")
    if len(columns) > 256:
        raise ValueError("单个输入最多支持 256 列")
    rows = []
    for values in reader:
        if not values:
            continue
        if len(values) != len(columns):
            raise ValueError("CSV 数据行与表头列数不一致")
        if len(rows) + 1 > MAX_ROWS or (len(rows) + 1) * len(columns) > MAX_CELLS:
            raise ValueError("单个输入最多 5000 行、10 万个单元格，请提供任务相关子表")
        rows.append(dict(zip(columns, values)))
    return rows


class CsvEvidenceTool(ToolBase):
    is_read_only = True
    is_concurrency_safe = False

    def __init__(self, function: Callable, source: str, origin: str, roots: tuple[Path, ...]):
        super().__init__()
        self.name = function.__name__
        self.source = source
        self.origin = origin
        self.function = function
        self.roots = roots
        self.description = f"{source}（{origin}）。{inspect.getdoc(function) or ''}"
        self.table_args = {}
        annotations = get_type_hints(function)
        fields = {}
        for key, param in inspect.signature(function).parameters.items():
            if key.endswith("_rows"):
                file_key = key.removesuffix("_rows") + "_csv"
                self.table_args[file_key] = key
                fields[file_key] = (str, Field(description="UTF-8 CSV 路径；相对工作目录或宿主公开的绝对路径"))
            else:
                default = ... if param.default == inspect.Parameter.empty else param.default
                fields[key] = (annotations[key], default)
        self.args = create_model(self.name + "_args", __config__=ConfigDict(extra="forbid", strict=True),
                                 **fields)
        self.input_schema = self.args.model_json_schema()

    async def check_permissions(self, tool_input, context):
        return PermissionDecision(behavior=PermissionBehavior.ALLOW,
                                  message="只读本次任务授权的 CSV 数据")

    async def call(self, **kwargs):
        try:
            params = self.args.model_validate(kwargs).model_dump()
            for file_key, arg in self.table_args.items():
                params[arg] = _read_table(params.pop(file_key), self.roots)
            result = self.function(**params)
            payload = {"source": self.source, "implementation": self.origin, "result": result}
            state = ToolResultState.SUCCESS
        except (ValidationError, KeyError):
            payload = {"error": "参数或列名与表结构不匹配，请检查工具定义及 CSV 表头"}
            state = ToolResultState.ERROR
        except (UnicodeError, csv.Error, OSError):
            payload = {"error": "无法读取授权的 UTF-8 CSV；请核对路径、编码和表结构"}
            state = ToolResultState.ERROR
        except ValueError as exc:
            payload = {"error": str(exc)}
            state = ToolResultState.ERROR
        text = json.dumps(payload, ensure_ascii=False, allow_nan=False)
        return ToolChunk(content=[TextBlock(text=text)], state=state)


def literature_group(workdir: Path, read_dirs: tuple[Path, ...] = ()) -> ToolGroup:
    roots = tuple(dict.fromkeys(Path(p).resolve() for p in (workdir, *read_dirs)))
    tools = [CsvEvidenceTool(fn, source, origin, roots)
             for module in MODULES for fn, source, origin in module.TOOLS]
    return ToolGroup(
        name="literature",
        description="表内质量、实体匹配、修复核验、跨表关联和临床时间窗的本机只读检查，无需部署模型。",
        instructions="按问题选用具体工具。输入是公开目录内带表头的 UTF-8 CSV；"
                     "每份上限 2 MiB、5000 行、256 列及 10 万格。可在工作目录准备投影或子表，"
                     "并标明样本范围。根据返回的证据决定保留、复核或修复。",
        tools=tools,
    )
