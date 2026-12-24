"""Optional post-Val optimization of the script-only path. No Test inputs here."""
from __future__ import annotations

import asyncio
import hashlib
import json
import statistics
import time
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory

from workflow.graph_prefix import find_sites, materialize
from workflow.graph_replay import execute_stage, load_graph_submission, snapshot_code, tree_sha256
from workflow.graph_standalone import standalone_argv


SPLITS = ("train", "validation")
REPEATS = 3
MIN_GAIN = 0.05


def _sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _tables(root):
    files = sorted(root.rglob("*.csv"))
    if not files or any(p.is_symlink() or not p.is_file() for p in files):
        raise ValueError("incomplete table set")
    hashes = {p.relative_to(root).as_posix(): _sha(p) for p in files}
    return hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()


async def _replay(code, raw, root, timeout):
    sub = load_graph_submission(code)
    repaired, result, reviews = root / "repaired", root / "result", root / "agent_reviews.csv"
    start = time.monotonic()
    await execute_stage(workdir=code, argv=standalone_argv(sub.repair_argv), raw_root=raw,
                        predictions=None, output_dir=repaired, runtime_dir=root / "repair_runtime",
                        review_path=reviews, timeout_seconds=timeout)
    await execute_stage(workdir=code, argv=standalone_argv(sub.convert_argv), raw_root=repaired,
                        predictions=None, output_dir=result, runtime_dir=root / "convert_runtime",
                        timeout_seconds=timeout)
    elapsed = time.monotonic() - start
    return elapsed, {"repaired": _tables(repaired), "result": _tables(result), "reviews": _sha(reviews)}


def _large_group(count):
    """Benchmark only the fixed lookup primitive. No execution of submitted code."""
    if count not in (1, 2):
        raise ValueError("invalid prefix")
    rows = list(range(4096))
    original, candidate = [], []
    for _ in range(REPEATS):
        start = time.perf_counter()
        expected = [[p for p in rows if p != current][:count] for current in rows]
        original.append(time.perf_counter() - start)
        start = time.perf_counter()
        actual = [[*islice((p for p in rows if p != current), count)] for current in rows]
        candidate.append(time.perf_counter() - start)
        if expected != actual:
            raise ValueError("prefix drift")
    return round(statistics.median(original) / statistics.median(candidate), 2)


def _gain_basis(report):
    timings = report["paired_seconds"]
    old, new = (statistics.median(timings[k]) for k in ("original", "candidate"))
    if not 0 < new < old:
        return None
    if new <= (1 - MIN_GAIN) * old:
        return "paired_replay"
    # Small Train/Val splits often contain very short lists. In the noise
    # band require separate scale evidence for every rewritten prefix size.
    limits = {str(edit["limit"]) for edit in report["edits"]}
    stress = report.get("synthetic_lookup_speedup", {})
    if limits and set(stress) == limits and min(stress.values()) >= 10:
        return "synthetic_lookup_and_faster_replay"
    return None


async def _verify(source, candidate, inputs, baseline, timeout, scratch, report):
    # Compare against the unmodified *standalone* evidence. Alarm-trigger labels
    # in the graph run can legitimately differ from the script-only review.
    expected = {split: {key: _tables(baseline / split / key) for key in ("repaired", "result")}
                for split in SPLITS}
    timings = report["paired_seconds"] = {"original": [], "candidate": []}
    versions = {"original": source, "candidate": candidate}
    for i in range(REPEATS):
        for version in (list(versions) if i % 2 == 0 else list(reversed(versions))):
            total = 0.0
            for split in SPLITS:
                with TemporaryDirectory(dir=scratch) as tmp:
                    seconds, hashes = await _replay(versions[version], inputs[split], Path(tmp), timeout)
                if i == 0 and version == "original":
                    expected[split]["reviews"] = hashes["reviews"]
                if hashes != expected[split]:
                    report.update(reason="output_mismatch", split=split, version=version,
                                  changed=[k for k in expected[split] if expected[split][k] != hashes.get(k)])
                    return False
                total += seconds
            timings[version].append(total)
    report["equivalence"] = expected
    report["speedup"] = round(statistics.median(timings["original"]) /
                              statistics.median(timings["candidate"]), 4)
    if 1 < report["speedup"] < 1 / (1 - MIN_GAIN):
        report["synthetic_lookup_speedup"] = {
            str(k): _large_group(k) for k in sorted({e["limit"] for e in report["edits"]})}
    report["gain_basis"] = _gain_basis(report)
    if report["gain_basis"] is None:
        report["reason"] = "insufficient_speedup"
        return False
    return True


async def optimize_standalone(*, host: Path, winner: dict, inputs: dict[str, Path],
                              timeout: float, choose=None) -> dict:
    """The winner and its graph package remain immutable even on success."""
    original = winner["code_sha256"]
    report = dict(status="ORIGINAL", source_sha256=original, selected_sha256=original,
                  model_turns=0, usage={})
    phase = "check_source"
    try:
        source = host / "reproducible_snapshot/pipeline"
        if (winner["status"] != "SUCCESS_REPRODUCIBLE" or winner["standalone_identical"] is not True
                or (host / "test_reservation.json").exists() or tree_sha256(source) != original):
            return dict(report, reason="ineligible")
        sites = find_sites(source)
        report["candidates"] = len(sites)
        if not sites:
            return dict(report, reason="no_safe_sites")
        manifest = json.loads((host / "run_manifest.json").read_bytes())

        def inputs_match():
            return all(tree_sha256(inputs[s]) == manifest[s + "_raw_sha256"] for s in SPLITS)

        if set(inputs) != set(SPLITS) or not inputs_match():
            raise ValueError("Val inputs changed")
        phase = "agent"
        if choose is None:
            from agent.pipeline_optimizer import choose_sites
            choose = choose_sites
        report["model_turns"] = 1
        ids = await asyncio.wait_for(choose([s.describe(i) for i, s in enumerate(sites, 1)], report["usage"]),
                                     timeout=120)
        if ids == []:
            return dict(report, reason="agent_skipped")
        phase = "rewrite"
        with TemporaryDirectory(prefix="optimize-", dir=host) as scratch:
            tmp = Path(scratch)
            candidate = tmp / "pipeline"
            digest = materialize(source, original, candidate, ids)
            report.update(sites=ids, candidate_sha256=digest, edits=[
                dict(file=sites[i-1].file, line=sites[i-1].line, limit=sites[i-1].count) for i in ids])
            phase = "paired_replay"
            async with asyncio.timeout(timeout):
                passed = await _verify(source, candidate, inputs, host / "final_replay", timeout, tmp, report)
            if not passed:
                return report
            phase = "publish"
            if (tree_sha256(source) != original or tree_sha256(candidate) != digest or not inputs_match()
                    or (host / "test_reservation.json").exists()):
                raise ValueError("optimization inputs changed")
            candidate.rename(host / "optimized_pipeline")
            return dict(report, status="ADOPTED", selected_sha256=digest)
    except Exception as exc:
        return dict(report, reason=phase, error_type=type(exc).__name__)


def snapshot_standalone(source: Path, dest: Path, digest: str) -> str:
    """For script export only. Re-derive approved edits from the authenticated source."""
    source = source.resolve()
    if tree_sha256(source) != digest:
        raise ValueError("winner changed")
    host = source.parent.parent
    if source == host / "reproducible_snapshot/pipeline" and (host / "run_report.json").is_file():
        winner = json.loads((host / "run_report.json").read_bytes())
        opt = winner.get("script_optimization", {})
        if opt and opt.get("status") not in ("ORIGINAL", "ADOPTED"):
            raise ValueError("script optimization is not finalized")
        if opt.get("status") == "ADOPTED":
            if (winner["status"] != "SUCCESS_REPRODUCIBLE" or winner["standalone_identical"] is not True
                    or winner["code_sha256"] != digest or opt["source_sha256"] != digest
                    or any(len(opt["paired_seconds"][k]) != REPEATS for k in ("original", "candidate"))
                    or set(opt["equivalence"]) != set(SPLITS) or not _gain_basis(opt)):
                raise ValueError("unbound script optimization")
            # A modified artifact after adoption is an integrity failure. Never
            # replace a pinned version silently after publication.
            selected = opt["selected_sha256"]
            if (selected != opt["candidate_sha256"] or selected != tree_sha256(host / "optimized_pipeline")
                    or selected != materialize(source, digest, dest, opt["sites"])):
                raise ValueError("optimized script changed")
            return selected
    if snapshot_code(source, dest) != digest:
        raise ValueError("winner copy mismatch")
    return digest
