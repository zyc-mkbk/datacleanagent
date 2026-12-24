"""Apply only to a fresh, isolated release. Never edit a live application."""
import hashlib
from pathlib import Path
from layout import APP, OPS, JOB, need

def once(source,old,new):
    need(source.count(old)==1,'unexpected source revision')
    return source.replace(old,new)

def apply(app):
    library=app/'lib/agent_runtime.py'
    sandbox=app/'agent/harness_sandbox.py'
    gate=app/'lib/plan_budget.py'
    need(not gate.exists(),'guard already installed')
    a=library.read_text()
    wh=sandbox.read_text()
    wh=once(wh,'"lib/agent_runtime.py",','"lib/agent_runtime.py", "lib/plan_budget.py",')
    a=once(a,'        self._active_key_index = 0', '''        self._active_key_index = 0
        self._plan_budget = None
        if os.environ.get("DCA_PLAN_GUARD") == "1":
            from lib.plan_budget import PlanBudget, supported
            if not supported(base_url, kwargs.get("model", ""), self._api_keys):
                raise ValueError("quota guard requires the two configured MiniMax-M3 keys")
            self._plan_budget = PlanBudget()''')
    a=once(a,'    environment = {\n        "OPENAI_API_KEYS_JSON"', '    environment = {\n        **({"DCA_PLAN_GUARD": "1"} if os.environ.get("DCA_PLAN_GUARD") == "1" else {}),\n        "OPENAI_API_KEYS_JSON"')
    start=a.index('        start = self._active_key_index')
    end=a.index('        raise AllApiKeysRateLimitedError(',start)
    body=a[a.index('            try:',start):end].rstrip()
    body=once(body,'                last_error = exc','''                if self._plan_budget is not None:
                    self._plan_budget.rejected(key_index, exc)
                    if getattr(exc, "status_code", None) not in (402, 429):
                        quota_only = False
                last_error = exc''')
    body=once(body,'offset + 1 < len(self._api_keys)','offset + 1 < len(order)')
    body=once(body,'((key_index + 1) % len(self._api_keys)) + 1','order[offset + 1] + 1')
    block='''        for attempt in range(4):
            start = self._active_key_index
            order = (await self._plan_budget.order(self._api_keys, start)
                     if self._plan_budget is not None
                     else [(start + i) % len(self._api_keys) for i in range(len(self._api_keys))])
            quota_only = self._plan_budget is not None
            for offset, key_index in enumerate(order):
'''
    block+='\n'.join('    '+line for line in body.splitlines())+'\n'
    block+='''            if not quota_only:
                break
'''
    a=a[:start]+block+a[end:]
    for path,source in [(library,a),(sandbox,wh),(gate,(OPS/'plan_budget.py').read_text())]:
        compile(source,str(path),'exec')
    gate.write_text((OPS/'plan_budget.py').read_text())
    sandbox.write_text(wh)
    library.write_text(a)

if __name__=='__main__':
    need(APP==JOB/'app' and (JOB/'logs').is_dir() and not (JOB/'app.sha256').exists(),'release must be unsealed')
    apply(APP)

