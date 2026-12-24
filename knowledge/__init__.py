"""Read-only terminology connectors. Data extraction and model calls are separate."""

from dataclasses import dataclass
from importlib import import_module
import re


@dataclass(frozen=True)
class Connector:
    factory: object
    demo: str
    remote: bool = False
    agent_module: str | None = None


_registry = {}


def register(name, factory, *, demo, remote=True, agent_module=None):
    """Register a local factory or a lazy 'package.module:Class' reference."""
    if not re.fullmatch("[a-z][a-z0-9_]*", name) or name in _registry or name in {"list", "check"}:
        raise ValueError("无效或重复的知识库标识")
    _registry[name] = Connector(factory, demo, remote, agent_module)


def available():
    return dict(_registry)


class Resource:
    """Each provider implements find(term) and optionally related(record)."""

    def __init__(self, name, **options):
        try:
            spec = _registry[name]
        except KeyError:
            raise ValueError("知识库未注册") from None
        factory = spec.factory
        if isinstance(factory, str):
            module, symbol = factory.split(":")
            factory = getattr(import_module(module), symbol)
        self.name, self.demo, self.remote = name, spec.demo, spec.remote
        self.provider = factory(**options)

    async def query(self, term, *, relations=False):
        if not isinstance(term, str) or not term.strip() or len(term) > 250 or not term.isprintable():
            raise ValueError("每次查询一个独立的标准编码或术语")
        term = term.strip()
        found = await self.provider.find(term)
        status = "not_found"
        if found:
            status = (
                "found"
                if len(found) == 1
                and found[0]["match"] in {"identifier", "label", "exact_synonym", "label_or_synonym"}
                else "candidates"
            )
        links = {}
        if relations and status == "found" and hasattr(self.provider, "related"):
            links = await self.provider.related(found[0])
        return dict(
            resource=self.name,
            query=term,
            status=status,
            version=self.provider.version,
            source=self.provider.source,
            entries=found,
            relations=links,
        )


register("icd", "icd_agent.connector:ICD", agent_module="icd_agent.agent", demo="I49.01", remote=False)
register("mondo", "mondo_agent.connector:MONDO", agent_module="mondo_agent.agent", demo="ventricular fibrillation", remote=False)
register("hpo", "hpo_agent.connector:HPO", agent_module="hpo_agent.agent", demo="HP:0001943", remote=False)
register("loinc", "loinc_agent.connector:LOINC", agent_module="loinc_agent.agent", demo="2345-7")
