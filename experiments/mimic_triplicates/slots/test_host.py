"""Reuse the project's synthetic 12-table acceptance test under the host round timer."""
from pathlib import Path
import sys
import pytest

@pytest.mark.parametrize('tier,minimum',[('k29-1p6',0),('k29-4p7',900)])
def test_synthetic_host(tmp_path,monkeypatch,tier,minimum):
    from agent.graph_val_runner import GraphValidationRunner
    from graph import __main__ as entry
    import round_slots as r
    monkeypatch.syspath_prepend(str(Path.cwd()/'tests'))
    import test_graph_end_to_end as synthetic
    runners=[]
    virtual=[0.0]
    async def pass_time(delay):virtual[0]+=delay
    original=r.TurnGate.__init__
    def fake_clock(self,inner,gap):original(self,inner,gap,clock=lambda:virtual[0],sleep=pass_time)
    monkeypatch.setattr(r.TurnGate,'__init__',fake_clock)
    def factory(cfg):
        obj=r.make_runner(GraphValidationRunner,cfg,dict(minimum_turn_gap=minimum,
            method='round_spacing' if minimum else 'late_handoff'))
        runners.append(obj)
        return obj
    monkeypatch.setattr(entry,'GraphValidationRunner',factory)
    synthetic.test_twelve_tables_real_two_fits_from_seed_and_selfcheck(tmp_path,monkeypatch,tier)
    assert len(runners)==1
    agent=runners[0].worker
    if minimum:
        assert isinstance(agent,r.TurnGate)
        assert [w['waited_seconds'] for w in agent.waits]==[900,900]
        assert virtual[0]==1800
    else:
        assert not isinstance(agent,r.TurnGate)
        assert virtual[0]==0
