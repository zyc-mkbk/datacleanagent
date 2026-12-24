"""Run script execution tests only where the real sandbox can be installed."""

import json
import httpx
import subprocess
import sys

import pytest

from . import workspace
from .runtime import MODEL, ENDPOINT


@pytest.fixture(scope="module")
def mac_sandbox():
    if sys.platform != "darwin" or not workspace.SANDBOX.is_file():
        pytest.skip("Python tool requires macOS sandbox-exec")
    profile = (
        '(version 1)(deny default)(import "system.sb")(deny network* process-fork)'
        '(allow process-exec file-read* (literal "/usr/bin/true"))'
    )
    probe = subprocess.run(
        [str(workspace.SANDBOX), "-p", profile, "/usr/bin/true"], capture_output=True, check=False
    )
    if probe.returncode == 71 and b"sandbox_apply: Operation not permitted" in probe.stderr:
        pytest.skip("Outer sandbox forbids nested sandbox-exec. Run the same tests in Terminal.")
    assert probe.returncode == 0, probe.stderr


def setup_provider(monkeypatch, steps, *, retry=False):
    """Use the real SDK but intercept transport. Never read project credentials."""
    import config_loader

    monkeypatch.setattr(
        config_loader,
        "get_agent_config",
        lambda: dict(model=MODEL, base_url=ENDPOINT, api_keys=["mock1", "mock2"]),
    )
    for k in ("MINIMAX_API_KEY", "DCA_MODEL_CONFIG", "DCA_SKIP_LOCAL_MODEL_CONFIG"):
        monkeypatch.delenv(k, raising=False)
    events = []

    async def send(transport, req):
        payload = json.loads(req.content)
        assert str(req.url) == ENDPOINT + "/chat/completions" and payload["model"] == MODEL
        step = len(events)
        messages = str(payload["messages"])
        events.append((req.headers["authorization"], messages))
        if retry and step == 0:
            return httpx.Response(429, json={"error": {"message": "throttle"}})
        name, params = steps[step - int(retry)]
        if name:
            item = dict(
                id=f"c{step}", type="function", function=dict(name=name, arguments=json.dumps(params))
            )
            choice = dict(
                index=0,
                finish_reason="tool_calls",
                message=dict(role="assistant", content=None, tool_calls=[item]),
            )
        else:
            choice = dict(index=0, finish_reason="stop", message=dict(role="assistant", content="OK"))
        return httpx.Response(
            200,
            json=dict(
                id="mock",
                model=MODEL,
                object="chat.completion",
                created=1,
                choices=[choice],
                usage=dict(prompt_tokens=4, completion_tokens=2, total_tokens=6),
            ),
        )

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", send)
    return events
