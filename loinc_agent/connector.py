"""Only explicitly supplied public LOINC terms or codes can reach the official service."""

import httpx
from .tools import CODE, LOOKUP, SEARCH, AXES, Loinc, LookupErrorLOINC, credentials


class LOINC:
    version = ""
    source = LOOKUP

    async def find(self, term):
        if CODE.fullmatch(term):
            action, self.source = "lookup", LOOKUP
        else:
            action, self.source = "search", SEARCH
        async with httpx.AsyncClient(
            auth=credentials(), follow_redirects=False, trust_env=False, timeout=25
        ) as client:
            api = Loinc(client)
            try:
                data = await api.query(action, term)
            except LookupErrorLOINC as exc:
                raise ValueError(f"LOINC 查询未完成（{exc}），请核对公开术语或服务状态") from None
            self.version = api.version
        if action == "search":
            return [dict(id=r["code"], name=r["name"], match="candidate", status=r["status"]) for r in data]
        self.axes = {k: v for k, v in data.items() if k in AXES and v}
        return [
            dict(
                id=data["code"], name=data["display"], match="identifier", inactive=data.get("inactive", "")
            )
        ]

    async def related(self, entry):
        return dict(self.axes)
