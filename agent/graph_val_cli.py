"""Run the opt-in graph-adaptive Val experiment from an explicit JSON config."""
from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from agent.graph_val_runner import GraphValConfig, GraphValidationRunner
from agent.terminal import run_with_terminal_signals


def load_config(path: Path) -> GraphValConfig:
    data = json.loads(path.read_text(encoding="utf-8"))
    path_keys = {"project_root", "experiment_dir", "train_raw", "train_reference", "validation_raw", "validation_gold",
                 "evaluation_manifest", "model_bundle", "source_graph_dir", "source_supervision_dir", "source_embedding_dir", "embedding_model_dir", "graph_cache_dir",
                 "validation_clean_split"}
    data.setdefault("project_root", str(Path(__file__).resolve().parents[1]))
    for name in path_keys & data.keys():
        if data[name] is not None:
            value = Path(data[name]).expanduser()
            data[name] = (path.parent / value).resolve() if not value.is_absolute() else value.resolve()
    return GraphValConfig(**data)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run separate Val with per-round R-GCN adaptation; no automatic Test run.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--prompt-file", type=Path, required=True)
    args = parser.parse_args()
    config = load_config(args.config.expanduser().resolve())
    prompt = args.prompt_file.read_text(encoding="utf-8")
    report, received = asyncio.run(run_with_terminal_signals(GraphValidationRunner(config).run(prompt)))
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if received:
        return 128 + int(received)
    return 0 if report["status"] == "SUCCESS_REPRODUCIBLE" else 1


if __name__ == "__main__":
    raise SystemExit(main())
