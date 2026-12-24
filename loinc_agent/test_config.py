"""Private configuration stays on the host. No model requests are made."""
import asyncio

import pytest

from . import agent


def test_dataclean_key_list(monkeypatch, tmp_path):
    keyfile = tmp_path / "test.yaml"
    keyfile.write_text("react_planner:\n  api_keys: ['', placeholder]\n")
    monkeypatch.delenv("MINIMAX_API_KEY", raising=False)
    monkeypatch.delenv("DCA_SKIP_LOCAL_MODEL_CONFIG", raising=False)
    monkeypatch.setenv("DCA_MODEL_CONFIG", str(keyfile))
    model = agent.minimax()
    try:
        assert model.model == "MiniMax-M3"
        assert str(model.client.base_url).rstrip("/") == agent.ENDPOINT
    finally:
        asyncio.run(model.client.close())
    keyfile.write_text("react_planner:\n  api_keys: [placeholder]\n  base_url: https://other.invalid\n")
    with pytest.raises(SystemExit):
        agent.minimax()
