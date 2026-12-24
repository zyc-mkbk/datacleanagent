"""Wrapper normalization must never make a nonplan actionable."""
import pytest

from agent.pipeline_optimizer import _parse_sites


@pytest.mark.parametrize("text,expected", [
    ('{"sites":[1]}', [1]),
    ('<think>irrelevant</think> \n {"sites":[]}', []),
    ('```json\n{"sites":[2,1]}\n```', [2, 1]),
    ('<think>irrelevant</think>\n```JSON\n{"sites":[2]}\n```', [2]),
])
def test_single_plan_wrapper(text, expected):
    metadata = {}
    assert _parse_sites(text, [{"id": 1}, {"id": 2}], metadata) == expected
    assert "irrelevant" not in str(metadata)


@pytest.mark.parametrize("text", [
    'prefix {"sites":[1]}', '{"sites":[1]} trailing', '<think>{"sites":[1]}',
    '<think>{"sites":[1]}</think>', '{"sites":[1],"sites":[2]}', '{"sites":[],"code":""}',
    '{"sites":[true]}', '{"sites":[1,1]}', '{"sites":[9]}', '{"sites":"1"}',
    '```python\n{"sites":[1]}\n```', '{}', '[]', '{"sites":[]}\n{"sites":[1]}',
])
def test_reject_ambiguous_or_unknown_plan(text):
    with pytest.raises(ValueError):
        _parse_sites(text, [{"id": 1}, {"id": 2}], {})
