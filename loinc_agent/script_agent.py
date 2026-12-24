"""Backward-compatible entry point for the script-based LOINC Agent."""

if __package__:
    from .agent import NATIVE, PROMPT, build_agent, cli, decide, load_item, project_data, run
else:
    from agent import NATIVE, PROMPT, build_agent, cli, decide, load_item, project_data, run

__all__ = ["NATIVE", "PROMPT", "build_agent", "cli", "decide", "load_item", "project_data", "run"]

if __name__ == "__main__":
    cli()
