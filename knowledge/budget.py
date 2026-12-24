"""Bound all MiniMax HTTP attempts, including failovers, per call and per run."""

from contextlib import contextmanager
import json
from lib.agent_runtime import ModelRequestLimitReached
from lib.terminology.runtime import ENDPOINT, MODEL


class Budget:
    """Count actual HTTP attempts including key rotation across both phases."""

    def __init__(self, model, limit):
        self.model, self.limit, self.used = model, limit, 0
        self.switches = []
        self.stop = None

    @property
    def available(self):
        return not self.stop and self.used < self.limit

    @contextmanager
    def session(self, record, per_item):
        start = self.used
        client = self.model.client._client
        if client.trust_env or client.follow_redirects or self.model.model != MODEL:
            raise ValueError("必须使用项目直连 MiniMax-M3")

        async def guard(request):
            if (
                str(request.url) != ENDPOINT + "/chat/completions"
                or request.method != "POST"
                or json.loads(request.content).get("model") != MODEL
            ):
                raise ValueError("拒绝向其他服务发送请求")
            if not self.available or self.used - start >= per_item:
                raise ModelRequestLimitReached()
            self.used += 1

        old_callback = self.model.on_failover
        self.model.on_failover = self.switches.append
        hooks = client.event_hooks["request"]
        hooks.insert(0, guard)
        try:
            yield
        except Exception as exc:
            reason = type(exc).__name__
            record["error"] = reason
            if reason in {
                "AllApiKeysRateLimitedError",
                "AuthenticationError",
                "PermissionDeniedError",
                "RateLimitError",
                "APIStatusError",
                "BadRequestError",
            }:
                self.stop = reason
        finally:
            record["model_requests"] = self.used - start
            hooks.remove(guard)
            self.model.on_failover = old_callback
