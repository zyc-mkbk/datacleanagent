"""Host model settings for Data Clean Agent. Workers receive an explicit snapshot."""
from copy import deepcopy
import os
from pathlib import Path

import yaml


PROJECT_ROOT = Path(__file__).resolve().parent


def _read_mapping(path: Path) -> dict:
    with path.open(encoding="utf-8") as stream:
        settings = yaml.safe_load(stream)
    if not isinstance(settings, dict):
        raise ValueError(f"模型配置必须是 YAML 映射：{path}")
    return settings


def get_agent_config(agent_key: str = "react_planner") -> dict:
    settings = _read_mapping(PROJECT_ROOT / "model_config.yaml")
    defaults = settings.get(agent_key, settings["react_planner"])
    config = deepcopy(defaults)
    if os.environ.get("DCA_SKIP_LOCAL_MODEL_CONFIG") != "1":
        explicit = os.environ.get("DCA_MODEL_CONFIG")
        private = Path(explicit).expanduser() if explicit else PROJECT_ROOT / "model_config.local.yaml"
        if explicit or private.exists():
            overrides = _read_mapping(private)
            section = overrides.get(agent_key, overrides.get("react_planner", {}))
            if not isinstance(section, dict):
                raise ValueError(f"配置项 {agent_key} 必须是 YAML 映射")
            config.update(section)
    return config
