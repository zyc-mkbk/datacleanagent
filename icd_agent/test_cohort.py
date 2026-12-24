"""Public ICD data or synthetic inputs. All model transport is mocked."""

import asyncio
from collections import Counter
import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from . import gem as source
from .codes import code_key
from .review import assess
from .replay import FrozenRules
from .session import Consultation

K29 = {"version": "10", "include": ["K29.*"]}


def codes(*values, version="9"):
    return [dict(version=version, code=value) for value in values]


@pytest.fixture(scope="module")
def gem():
    files = [*source.FILES, "diagnoses_9.json", "diagnoses_10.json"]
    if not all((source.ROOT / f).is_file() for f in files):
        pytest.skip("需先准备公开 ICD 词表和 CDC FY2018 资料，测试不执行下载")
    return source.DiagnosisGEM()


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    import socket
    monkeypatch.setattr(socket.socket, "connect", lambda *a, **kw: pytest.fail("network not allowed"))


@pytest.mark.parametrize("value", [53550, None, "53.550", "535..50", "535*.", "ALIAS_53550", "12345678", "../"])
def test_reject_non_codes(value):
    with pytest.raises(ValueError):
        code_key("9", value, allow_prefix=True)


def test_flag_positions_and_integrity(tmp_path, monkeypatch):
    assert source.decode_flags("10123") == dict(flags="10123", approximate=True, no_map=False,
                                                combination=True, scenario=2, choice_list=3)
    assert source.decode_flags("11000")["no_map"]
    for bad in ["1000", "11111", "10010", "10100", "10101", "1000A"]:
        with pytest.raises(ValueError):
            source.decode_flags(bad)
    monkeypatch.setattr(source, "ROOT", tmp_path)
    (tmp_path / source.GEM).write_bytes(b"0000 A000 00000\n")
    with pytest.raises(ValueError, match="CDC"):
        list(source._rows())
    with pytest.raises(ValueError, match="旧项目"):
        source.compare_legacy(tmp_path / source.GEM)


def test_official_full_coverage(gem):
    assert set(gem.forward) == set(gem.icd.books["9"])
    assert len(gem.forward) == 14567 and len(gem.inverse) == 17513
    assert sum(map(len, gem.forward.values())) == 24860
    assert sum(e["no_map"] for group in gem.forward.values() for e in group) == 422
    assert all(code_key(v, row[0]) == key for v, book in gem.icd.books.items() for key, row in book.items())


def test_exact_lookup_and_prefix(gem):
    old = gem.icd
    assert asyncio.run(old.find("535")) == []
    assert asyncio.run(old.find("535.50")) == asyncio.run(old.find("53550"))
    assert asyncio.run(old.find("53.550")) == []
    assert asyncio.run(old.find("K29"))[0]["kind"] == "heading"
    assert len(old.diagnoses_by_prefix(10, "K29.*")) == 18
    assert len(old.diagnoses_by_prefix("9", "535")) == 16
    assert old.diagnoses_by_prefix(9, "000") == []
    assert old.diagnoses_by_prefix(9, "001")[0]["id"] == "001.0"
    assert gem.lookup("9", "0010")["groups"][0]["entries"][0]["target"] == "A00.0"


def test_k29_all_three_prefixes(gem):
    data = assess(K29, codes("530*", "534.*", "535*", "53550"), gem=gem)
    assert data["dictionary_model_requests"] == 0
    rows = {r["code"]: r for r in data["rows"]}
    assert Counter(r[:3] for r in rows) == {"530": 22, "534": 18, "535": 16}
    assert Counter(r["verdict"] for r in rows.values()) == {"supported": 6, "unsupported": 11, "review": 39}
    assert all(not r["matching"] for k, r in rows.items() if not k.startswith("535"))
    assert rows["534.01"]["candidates"] == ["K28.0"]
    assert rows["534.21"]["candidates"] == ["K28.2"]
    assert rows["535.50"]["candidates"] == ["K29.70", "K29.90"]
    assert rows["535.50"]["candidate_scope"] == "all"
    assert rows["535.50"]["verdict"] == "review"
    assert rows["535.50"]["requested_by"] == ["535*", "53550"]
    for key in ("535.70", "535.71"):
        assert rows[key]["candidates"] == ["K52.81"]
        assert rows[key]["candidate_scope"] == "none"
        assert rows[key]["verdict"] == "review"
    assert rows["535.00"]["verdict"] == "supported"
    assert rows["530.81"]["verdict"] == "unsupported"


def test_partial_and_exclusion(gem):
    spec = dict(K29, exclude=["K29.90"])
    a = assess(spec, codes("53550") + codes("K29.90", "K29.70", version="10"), gem=gem)
    by_key = {r["id"]: r for r in a["rows"]}
    assert by_key["9:53550"]["candidate_scope"] == "partial"
    assert by_key["9:53550"]["verdict"] == "review"
    assert by_key["10:K2990"]["verdict"] == "unsupported"
    assert by_key["10:K2970"]["verdict"] == "supported"
    with pytest.raises(ValueError):
        assess({"version": "10", "include": ["K29"]}, codes("53550"), gem=gem)


def test_missing_and_explicit_nodx_differ(gem, monkeypatch):
    monkeypatch.delitem(gem.forward, "53550")
    result = assess(K29, codes("36570", "0000", "53550", "000*"), gem=gem)
    assert {r["mapping_status"] for r in result["rows"]} == {"not_found", "missing_mapping", "no_map"}
    assert all(r["verdict"] == "review" and not r["candidates"] for r in result["rows"])
    edge = gem.lookup(9, "36570")["groups"][0]["entries"][0]
    assert edge["flags"] == "11000" and edge["target"] is None


def test_reverse_not_equivalence(gem):
    a = gem.lookup("10", "K29.70")
    assert a["direction"] == "reverse_index" and a["status"] == "reverse_candidates"
    assert a["groups"][0]["source"]["code"] == "535.50"
    assert {e["target"] for e in a["groups"][0]["entries"]} == {"K29.70", "K29.90"}
    a = assess(dict(version="9", include=["535*"]), codes("K29.00", "A01.01", version="10"), gem=gem)
    assert all(r["verdict"] == "review" for r in a["rows"])
    assert {r["mapping_status"] for r in a["rows"]} == {"reverse_candidates", "no_reverse_hit"}


def test_combinations_not_flattened(gem):
    record = gem.lookup(9, "754.35")["groups"][0]
    assert set(record["scenarios"]) == {"1", "2"}
    assert all(set(s) == {"1", "2"} for s in record["scenarios"].values())
    group = gem.lookup(9, "249.11")["groups"][0]
    assert len(group["scenarios"]["1"]["1"]) == 2
    assert len(group["scenarios"]["1"]["2"]) == 1
    row = assess(dict(version="10", include=["A70"]), codes("0730"), gem=gem)["rows"][0]
    assert row["verdict"] == "review" and "组合" in row["reason"]


def test_i48_and_n18(gem):
    i48 = assess(dict(version="10", include=["I48*"]), codes("42731", "427.32"), gem=gem)
    assert [r["candidates"] for r in i48["rows"]] == [["I48.91"], ["I48.92"]]
    assert all(r["verdict"] == "review" for r in i48["rows"])
    n18 = assess(dict(version="10", include=["N18*"]), codes("585*"), gem=gem)
    rows = {r["code"]: r for r in n18["rows"]}
    assert len(rows) == 7 and rows["585.4"]["verdict"] == "supported"
    assert rows["585.3"]["verdict"] == "review"
    assert rows["585.3"]["evidence"][0]["entries"][0]["current_kind"] == "heading"


def test_phases_data_minimization_and_integrity(gem, tmp_path):
    path = tmp_path / "job"
    with pytest.raises(ValueError):
        Consultation(path, "test")
    job = Consultation(path, "val", gem=gem)
    with pytest.raises(ValueError):
        job.request(K29, [dict(version="9", code="53550", subject_id="synthetic")])
    with pytest.raises(ValueError):
        job.request(dict(K29, note="synthetic"), codes("53550"))
    assert not path.exists()
    req = job.request(K29, codes("53500", "53550"))
    assert (path / "codes.csv").is_file()
    with pytest.raises(FileExistsError):
        job.request(K29, codes("53500"))
    with pytest.raises(ValueError):
        Consultation(path, "dev").adopt(req["sha256"], ["9:53500"])
    for ids in [["9:53550"], ["9:99999"], ["9:53500", "9:53500"]]:
        with pytest.raises(ValueError):
            job.adopt(req["sha256"], ids)
    with pytest.raises(ValueError):
        job.adopt("0" * 64, ["9:53500"])
    adopt = job.adopt(req["sha256"], ["9:53500"])
    assert adopt["data"]["not_adopted"] == ["9:53550"]
    artifact = job.freeze(adopt["sha256"])
    with pytest.raises(FileExistsError):
        job.adopt(req["sha256"], ["9:53500"])
    with pytest.raises(FileExistsError):
        job.freeze(adopt["sha256"])
    target = path / "frozen.json"
    with pytest.raises(ValueError):
        FrozenRules(target, expected_sha256="f" * 64)
    artifact["data"]["rules"]["9:53550"] = "include"
    target.write_text(json.dumps(artifact))
    with pytest.raises(ValueError):
        FrozenRules(target)


def test_no_test_dependencies(gem, tmp_path):
    path = tmp_path / "job"
    job = Consultation(path, "val", gem=gem)
    req = job.request(dict(version="10", include=["A00*"]), codes("0010", "53500", "0011"))
    chosen = job.adopt(req["sha256"], ["9:0010", "9:53500"])
    packet = job.freeze(chosen["sha256"])
    mini = tmp_path / "isolated"
    mini.mkdir()
    for file in ("__init__.py", "codes.py", "replay.py"):
        shutil.copyfile(Path(__file__).with_name(file), mini / file)
    script = """
import sys
sys.path.insert(0, '.')
from isolated.replay import FrozenRules
rules = FrozenRules('job/frozen.json', expected_sha256=sys.argv[1])
assert [rules.classify('9', c) for c in ('001.0','53500','0011','99999',None)] == [
    'include','exclude','review','review','review']
assert rules.classify(10, '0010') == 'review'
assert not {'httpx', 'agentscope', 'socket'}.intersection(sys.modules)
"""
    subprocess.run([sys.executable, "-ISB", "-c", script, packet["sha256"]], cwd=tmp_path, check=True)


def test_main_tools_no_implicit_adoption(gem, tmp_path):
    from .adapter import main_tools

    job = Consultation(tmp_path / "direct", "val", gem=gem)
    tools = main_tools(job)
    assert [t.name for t in tools] == ["review_icd_codes", "adopt_icd_codes"]
    answer = asyncio.run(tools[0].call(definition=K29, candidates=codes("53500")))
    assert not (job.directory / "adoption.json").exists()
    request = json.loads(answer.content[0].text)
    reply = asyncio.run(tools[1].call(request_sha256=request["request_sha256"], selected=["9:53500"]))
    assert json.loads(reply.content[0].text)["rules"] == {"9:53500": "include"}


@pytest.mark.parametrize("use_evidence", [True, False])
def test_agent_scope_with_mock_transport(gem, tmp_path, monkeypatch, use_evidence):
    from lib.terminology.runtime import minimax
    from lib.terminology.testing import setup_provider
    from .adapter import main_tools

    steps = ([("lookup_bound_icd", {})] if use_evidence else []) + [(None, None)]
    calls = setup_provider(monkeypatch, steps)
    job = Consultation(tmp_path / "delegated", "val", gem=gem)

    async def exercise():
        model = minimax()
        try:
            review, adopt = main_tools(job, specialist_model=model)
            answer = await review.call(definition=K29, candidates=codes("53500", "53550"))
            request = json.loads(answer.content[0].text)
            assert request["route"] == "agentscope_icd"
            chosen = await adopt.call(request_sha256=request["request_sha256"], selected=["9:53500"])
            packet = job.freeze(json.loads(chosen.content[0].text)["adoption_sha256"])
            assert packet["data"]["rules"] == {"9:53500": "include"}
        finally:
            await model.client.close()

    if use_evidence:
        asyncio.run(exercise())
        assert len(calls) == 2 and "535.50" in calls[1][1]
    else:
        with pytest.raises(ValueError, match="没有查询"):
            asyncio.run(exercise())
        assert not job.directory.exists()


def test_drifted_title_unknown_prefix_and_untrusted_input(gem, tmp_path):
    from .adapter import review_tool

    row = assess({"version": "10", "include": ["B96*"]}, codes("04141"), gem=gem)["rows"][0]
    assert row["verdict"] == "review" and "名称" in row["reason"]
    job = Consultation(tmp_path / "unknown", "dev", gem=gem)
    tool = review_tool(job, specialist_model=object())
    with pytest.raises(ValueError):
        asyncio.run(tool.call(definition=K29, candidates=[{"version": "9", "code": "patient text"}]))
    assert not job.directory.exists()
    msg = asyncio.run(tool.call(definition=K29, candidates=codes("000*")))
    assert json.loads(msg.content[0].text)["route"] == "local_unknown"


def test_cli_and_pinned_local_import(gem, monkeypatch, tmp_path, capsys):
    from .cohort import cli

    official = source.ROOT
    monkeypatch.setattr(source, "ROOT", tmp_path / "local")
    cli(["prepare", "--source", str(official)])
    assert json.loads(capsys.readouterr().out) == source.FILES
    cli(["map", "10", "K29.70"])
    group = json.loads(capsys.readouterr().out)["groups"][0]
    assert group["reverse_hit_lines"] == [e["line"] for e in group["entries"] if e["target"] == "K29.70"]
    cli(["prefix", "9", "534"])
    assert len(json.loads(capsys.readouterr().out)["entries"]) == 18
    directory = str(tmp_path / "stage")
    cli(["request", "val", directory, str(Path(__file__).with_name("example_k29.json"))])
    request = json.loads(capsys.readouterr().out)
    cli(["adopt", "val", directory, request["request_sha256"], "9:53500", "9:53081"])
    adoption = json.loads(capsys.readouterr().out)
    cli(["freeze", "val", directory, adoption["adoption_sha256"]])
    frozen = json.loads(capsys.readouterr().out)
    cli(["replay", frozen["artifact"], "9", "535.50", "--sha256", frozen["sha256"]])
    assert json.loads(capsys.readouterr().out) == {"decision": "review"}
