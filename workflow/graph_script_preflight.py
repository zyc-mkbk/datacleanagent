"""Use only declared source files. Never give scores, references or a model to the child."""
import hashlib
import json
import os
import sys
import zipfile
from dataclasses import replace
from pathlib import Path

from agent.harness_sandbox import require_path_isolated
from agent.harness import directory_sha256, snapshot_agent_workdir
from agent.test_harness import (
    ReplayRequest, TestPreflight, TestPreflightConfig, _GraphBinding, _run_frozen_replay,
)
from agent.linux_graph_sandbox import offline_command
from graph.profiles import graph_profile
from workflow.graph_replay import tree_sha256
from workflow.graph_script_export import export, export_rehearsal
from scoring.final import score_final


APP = Path(__file__).resolve().parents[1]


def need(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def save(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())


def hashes(root):
    return {p.relative_to(root).as_posix(): sha(p) for p in root.rglob("*.csv")}


async def offline(request):
    prefix = offline_command if sys.platform == "linux" else None
    return await _run_frozen_replay(replace(request, train_reference=None), sandbox_prefix=prefix)


async def preflight_winner(validation: Path, output: Path, progress=print) -> dict:
    """Bind a fresh standalone rehearsal to the published winner, without opening Test."""
    host = validation.expanduser().resolve() / "host"
    package = host / "reproducible_snapshot"
    binding = _GraphBinding.load(package)
    need(binding is not None, "expected a graph Val winner")
    manifest = read(host / "run_manifest.json")
    report = read(host / "run_report.json")
    need(report["status"] == "SUCCESS_REPRODUCIBLE" and report.get("standalone_identical") is True,
         "expected a reproducible standalone Val winner")
    need(not os.path.lexists(host / "test_reservation.json"), "Test already reserved")
    root = output.expanduser().absolute()
    cfg = manifest["configuration"]
    inputs = [Path(cfg[key]) for key in ("train_raw", "validation_raw", "train_reference",
                                        "validation_clean_split", "validation_gold") if cfg.get(key)]
    require_path_isolated(root, [host.parent, *inputs], error_message="preflight overlaps Val or data")
    best = {"round": report["selected_code_round"], "score": report["best_score"],
            "code_sha256": binding.identity["code_sha256"]}
    root.mkdir(mode=0o700)
    return await prepare(root.resolve(), package / "pipeline", host / "final_replay", best,
                         binding.identity, manifest, progress)


async def _check_split(split, *, script, digest, host, manifest, cohort, baseline, tables, best, proof, rehearsal):
    """Only raw input and the standalone bundle enter the replay sandbox."""
    cfg = manifest["configuration"]
    raw = Path(cfg[split + "_raw"])
    raw_digest = manifest[split + "_raw_sha256"]
    need(tree_sha256(raw) == raw_digest, "input changed")
    dest = host / split
    dest.mkdir()
    replay = await offline(ReplayRequest(
        "validation_replay", script, raw, None, dest / "runtime", dest / "result", 3600,
    ))
    need(replay.status == "SUCCESS" and replay.output_file_count == cohort.targets,
         "sandbox failed " + replay.status)
    need(digest == directory_sha256(script) and tree_sha256(raw) == raw_digest, "replay input drift")

    artifact = replay.result_root / "script_reviews.zip"
    with zipfile.ZipFile(artifact) as archive:
        info = json.loads(archive.read("execution.json"))
        with archive.open("reviews.csv") as stream:
            need(hashlib.file_digest(stream, "sha256").hexdigest() == info["reviews_sha256"], "review drift")
    if proof.get("status") == "ADOPTED":
        need(proof["selected_sha256"] == tree_sha256(script / "steps")
             and proof["equivalence"][split]["reviews"] == info["reviews_sha256"],
             "optimized code or standalone review changed")

    repaired = hashes(baseline / split / "repaired")
    targets = hashes(baseline / split / "result")
    need(len(repaired) == cohort.raw_tables and set(targets) == tables
         and hashes(replay.result_root) == info["result"], "table set drift")
    score_path = baseline / ("train_score.json" if split == "train" else "val_score.json")
    score = read(score_path)["metrics"]["composite_score"]
    check = dict(repaired_equal=sum(v == info["repaired"].get(k) for k, v in repaired.items()),
                 targets_equal=sum(v == info["result"].get(k) for k, v in targets.items()),
                 original_score=score, elapsed_s=round(replay.duration_seconds, 2))
    print(split, check, flush=True)
    if not rehearsal:
        need(repaired == info["repaired"] and targets == info["result"], "standalone drift on " + split)
    if split == "validation":
        need(score == best["score"], "Val final replay score mismatch")
        metrics = score_final(raw.parent, Path(cfg["validation_clean_split"]), evidence=artifact)
        need(metrics["status"] == "PASS" and metrics["caliber"] == "final"
             and metrics["split"] == "validation", "Val error scoring")
        save(host / "validation_final.json", metrics)
    return check


async def prepare(root, source, baseline, best, identity, manifest, progress, rehearsal=False):
    """Prepare a new script-only run. Test reservation stays with the job supervisor."""
    cfg = manifest["configuration"]
    src = Path(cfg["experiment_dir"]) / "host"
    cohort = graph_profile(cfg["benchmark_profile"])
    need(cohort and manifest.get("error_metrics_scope") == "final", "expected a registered final run")
    need(not os.path.lexists(src / "test_reservation.json"), "Test already reserved")
    need(read(src / "run_manifest.json") == manifest, "Val manifest mismatch")
    script = root / "script"
    host = root / "val/host"
    frozen = host / "reproducible_snapshot"
    evaluation = Path(cfg["evaluation_manifest"])
    tables = set(read(evaluation)["files"])
    need(len(tables) == cohort.targets and sha(evaluation) == manifest["evaluation_manifest_sha256"],
         "wrong target schema")
    if rehearsal:
        need(identity == {"rehearsal": True} and baseline == src / "rounds" / f"round_{best['round']:04d}"
             and source == baseline / "code", "unbound rehearsal")
        proof = {}
        digest = export_rehearsal(source, script, best["code_sha256"], tables)
    else:
        report = read(src / "run_report.json")
        need(source == src / "reproducible_snapshot/pipeline" and baseline == src / "final_replay"
             and report["selected_code_round"] == best["round"] and report["best_score"] == best["score"]
             and _GraphBinding.load(source.parent).identity == identity, "wrong frozen winner")
        proof = report.get("script_optimization", {})
        digest = export(source, script, best["code_sha256"], tables)

    host.mkdir(parents=True)
    save(host / "run_manifest.json", dict(
        schema_version=1, mode="standalone_frozen_script", rehearsal=rehearsal,
        source_graph_val=identity, source_validation=str(src.parent), source_code_round=best["round"],
        train_reference=cfg["train_reference"], train_raw_sha256=manifest["train_raw_sha256"],
        validation_raw_sha256=manifest["validation_raw_sha256"], evaluation_manifest=str(evaluation),
        evaluation_manifest_sha256=manifest["evaluation_manifest_sha256"], no_graph_prediction=True,
        model_at_execution=None, error_metrics_scope="final", entry_sha256=sha(script / "standalone.py"),
    ))
    checks = {}
    for split in ("train", "validation"):
        progress("VERIFY_" + split.upper())
        checks[split] = await _check_split(
            split, script=script, digest=digest, host=host, manifest=manifest, cohort=cohort,
            baseline=baseline, tables=tables, best=best, proof=proof, rehearsal=rehearsal,
        )

    progress("PREFLIGHT")
    snapshot_agent_workdir(script, frozen)
    need(directory_sha256(frozen) == digest, "snapshot mismatch")
    identical = all(c["repaired_equal"] == cohort.raw_tables and c["targets_equal"] == cohort.targets
                    for c in checks.values())
    save(host / "run_report.json", dict(
        status="SUCCESS_REPRODUCIBLE" if identical else "REHEARSAL_DIFFERENT",
        evaluation_mode="standalone_frozen_script", rehearsal=rehearsal,
        reproducible_snapshot=str(frozen), frozen_snapshot_sha256=digest,
        source_code_sha256=best["code_sha256"], source_graph_val=identity,
        standalone_results=checks, reproducible_score=best["score"] if identical else None,
    ))
    need(identical, "rehearsal differences")
    config = TestPreflightConfig(APP, root / "val", root / "preflight", Path(cfg["train_raw"]), 3600)
    pre = await TestPreflight(config, replay_runner=offline).run()
    need(pre.status == "SUCCESS" and pre.frozen_snapshot_sha256 == digest and pre.test_execution_count == 0,
         "preflight failed")
    if not rehearsal:
        need(_GraphBinding.load(source.parent).identity == identity
             and not os.path.lexists(src / "test_reservation.json"), "Val changed during replay")
    att = root / "preflight/host/preflight_attestation.json"
    pin = dict(snapshot=digest, attestation=sha(att), report=sha(att.parent / "run_report.json"),
               validation_report=sha(host / "run_report.json"), validation_manifest=sha(host / "run_manifest.json"))
    save(root / "preflight_pin.json", pin)
    verify_preflight(root, pin, identity)
    return pin


def verify_preflight(root, pin, identity):
    """Recheck the bound reports, snapshots and attestation before allowing handoff."""
    host = root / "val/host"
    att = root / "preflight/host/preflight_attestation.json"
    need(read(root / "preflight_pin.json") == pin and sha(att) == pin["attestation"]
         and sha(att.parent / "run_report.json") == pin["report"]
         and sha(host / "run_report.json") == pin["validation_report"]
         and sha(host / "run_manifest.json") == pin["validation_manifest"], "attestation drift")
    pre = read(att.parent / "run_report.json")
    receipt = read(att)
    need(identity == read(host / "run_manifest.json")["source_graph_val"]
         and pin["snapshot"] == directory_sha256(root / "script") == directory_sha256(host / "reproducible_snapshot")
         == read(host / "run_report.json")["frozen_snapshot_sha256"] == receipt["frozen_snapshot_sha256"]
         == pre["frozen_snapshot_sha256"] == directory_sha256(att.parent / "frozen_snapshot"), "snapshot changed")
    need(receipt["status"] == pre["status"] == pre["replay_status"] == "SUCCESS"
         and pre["test_execution_count"] == 0 and Path(pre["attestation"]) == att, "invalid preflight")
    return att
