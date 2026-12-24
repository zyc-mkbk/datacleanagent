"""Exercise the actual API rotation wrapper without a network or a live key."""
import asyncio
import time

def test_real_caller_recovers_timeout(monkeypatch,capsys):
    from lib import agent_runtime as rt,plan_budget as gate
    monkeypatch.setenv('DCA_PLAN_GUARD','1')
    log,waits=[],[]
    def row(s,w):
        t=int(time.time())
        return dict(at=t,slot=s,window=w,week=78,window_end=t+30,week_end=t+500)
    states=iter([[dict(slot=1,error='TimeoutError'),row(2,0)],[row(1,90),row(2,0)],
                 [dict(slot=1,error='TimeoutError'),row(2,92)]])
    monkeypatch.setattr(gate,'query',lambda keys: next(states))
    async def api(self,*a,**kw):
        log.append(kw['extra_headers']['Authorization'])
        return 'stub'
    async def wait(t):waits.append(t)
    monkeypatch.setattr(rt.ManagedOpenAIChatModel,'_call_api',api)
    monkeypatch.setattr(asyncio,'sleep',wait)
    async def loop():
        m=rt.RotatingOpenAIChatModel(model='MiniMax-M3',base_url='https://api.minimaxi.com/v1',api_keys=['stub-value-a','stub-value-b'])
        try:
            assert await m._call_api()=='stub' and await m._call_api()=='stub'
            assert m._plan_budget.requests==2 and waits==[30.]
        finally:
            await m.aclose()
    asyncio.run(loop())
    assert log==['Bearer stub-value-a','Bearer stub-value-b']
    capture=capsys.readouterr()
    assert 'stub-value' not in capture.err+capture.out
