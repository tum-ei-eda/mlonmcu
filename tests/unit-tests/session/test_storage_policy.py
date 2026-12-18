# SPDX-License-Identifier: Apache-2.0
"""Checkpoint ordering, scratch ownership, persistent diagnostics and streamed ETISS traces."""

import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from mlonmcu.artifact import Artifact, ArtifactFormat
from mlonmcu.platform.mlif.mlif import MlifPlatform
from mlonmcu.session import checkpoint
from mlonmcu.session.postprocess import corev_dynamic
from mlonmcu.session.run import Run, RunStage
from mlonmcu.setup.utils import execute
from mlonmcu.target.riscv.etiss_trace import InstructionTrace


def compile_run(tmp_path, **options):
    platform = MlifPlatform(config={"mlif.src_dir": str(tmp_path), **options})
    run = Run(idx=0, platforms=[platform], config={"session.cleanup": True, **options})
    run.init_directory(parent=tmp_path)
    run.checkpoint_enabled = True
    (platform.build_dir / "scratch").write_text("only for this compilation")
    return run, platform


@pytest.mark.parametrize("keep,cleanup", [(True, True), (False, True), (False, False)])
def test_after_checkpoint(tmp_path, monkeypatch, keep, cleanup):
    run, platform = compile_run(tmp_path, **{"mlif.keep_build_dir": keep, "session.cleanup": cleanup})
    calls = []

    def write(run, status):
        assert (platform.build_dir / "scratch").exists()
        calls.append(status)

    monkeypatch.setattr(checkpoint, "write", write)
    monkeypatch.setattr(run, "_execute_stage", lambda stage: None)
    run.execute_stage(RunStage.COMPILE)
    assert calls == ["running", "complete"]
    assert platform.build_dir.exists() == (keep or not cleanup)


@pytest.mark.parametrize("keep_failed", [True, False])
def test_failure_policy(tmp_path, monkeypatch, keep_failed):
    run, platform = compile_run(tmp_path, **{"session.keep_failed": keep_failed})
    monkeypatch.setattr(checkpoint, "write", lambda *_: None)

    def fail(stage):
        raise RuntimeError("compile failed")

    monkeypatch.setattr(run, "_execute_stage", fail)
    with pytest.raises(RuntimeError, match="compile failed"):
        run.execute_stage(RunStage.COMPILE)
    assert platform.build_dir.exists() == keep_failed


def test_cleanup_respects_ownership(tmp_path):
    run, platform = compile_run(tmp_path)
    owned = platform.build_dir
    platform.cleanup_build_dir(run.dir, [owned / "scratch"])
    assert owned.exists()
    outside = tmp_path / "external"
    owned.rename(outside)
    platform.build_dir = outside
    platform.cleanup_build_dir(run.dir, [])
    assert outside.exists()
    owned.symlink_to(outside, target_is_directory=True)
    platform.build_dir = owned
    platform.cleanup_build_dir(run.dir, [])
    assert (owned / "scratch").exists()


def test_selector_artifacts_survive_cleanup(tmp_path):
    run, platform = compile_run(tmp_path)
    db = []
    for i in range(2):
        folder = platform.build_dir / str(i)
        folder.mkdir()
        (folder / "test.obj.isel.json").write_text(json.dumps({"unit": i}))
        db.append({"directory": str(folder), "command": "clang -c test.c -o test.obj"})
    artifacts = list(platform._selector_artifacts(json.dumps(db)))
    assert len({a.name for a in artifacts}) == 2
    for artifact in artifacts:
        artifact.export(run.dir)
    platform.cleanup_build_dir(run.dir, [a.path for a in artifacts])
    assert not platform.build_dir.exists()
    assert [json.loads(a.path.read_text())["unit"] for a in artifacts] == [0, 1]


def line(pc, marker=False):
    return f"0x{pc:016x}: ".encode() + (
        b"csrrs # 11000000001000000010010101110011 [rd=10 | rs1=0 | csr=3074]\n"
        if marker
        else b"add # 00000000000000000000000000110011 []\n"
    )


@pytest.mark.parametrize("mode,keep", [("histogram", False), ("full", True), ("compressed", True)])
def test_pipe_counts_and_optional_retention(tmp_path, mode, keep):
    if mode == "compressed" and not shutil.which("zstd"):
        pytest.skip("zstd executable required")
    records = [line(4, True)] * 4 + [line(8)] * 4 + [line(4, True)] * 4
    with InstructionTrace("etiss", mode, "run", keep, tmp_path) as trace:
        assert trace.consume(b"diagnostic\n") is False
        for record in records:
            assert trace.consume(record) is True
        artifacts = trace.finish("# Run Instructions: 5\n")
    data = json.loads(artifacts[0].content)
    assert data == dict(scope="run", instructions=5, program_events=12, pc_hits={"0x4": 1, "0x8": 4})
    if keep:
        path = artifacts[1].path
        assert artifacts[1].fmt == ArtifactFormat.PATH
        content = path.read_bytes() if mode == "full" else subprocess.check_output(["zstd", "-dc", path])
        assert content == b"".join(records)
    else:
        assert len(artifacts) == 1 and not list(tmp_path.iterdir())


def test_mismatched_counters_not_published(tmp_path):
    with pytest.raises(ValueError, match="run interval"):
        with InstructionTrace("etiss", "full", "run", True, tmp_path) as trace:
            for _ in range(8):
                trace.consume(line(4, True))
            trace.finish("# Run Instructions: 7\n")
    assert not list(tmp_path.iterdir())


def test_failed_validation_then_successful_run(tmp_path):
    with InstructionTrace("etiss", "histogram", "run", False, tmp_path) as trace:
        for markers, code in [(6, 18), (8, 0)]:
            for record in [line(4, True)] * 4 + [line(8)] + [line(4, True)] * (markers - 4):
                trace.consume(record)
            trace.finish_program(f"# Run Instructions: 2\nMLONMCU EXIT: {code}\n")
        assert json.loads(trace.finish("")[0].content)["pc_hits"] == {"0x4": 2, "0x8": 2}


@pytest.mark.parametrize("count,exit_code", [(1, 0), (2, 18)])
def test_reject_invalid_six_marker_run(tmp_path, count, exit_code):
    with InstructionTrace("etiss", "histogram", "run", False, tmp_path) as trace:
        for _ in range(6):
            trace.consume(line(4, True))
        with pytest.raises(ValueError, match="run interval"):
            trace.finish(f"# Run Instructions: {count}\nMLONMCU EXIT: {exit_code}\n")


def test_no_trace_in_captured_output(tmp_path):
    with InstructionTrace("etiss", "histogram", "program", False, tmp_path) as trace:
        payload = b"x" * 100000
        code = f"import sys; out=sys.stdout.buffer; out.write({line(8)!r} * 20000); out.write(sys.stdin.buffer.read())"
        out = execute(sys.executable, "-c", code, stdin_data=payload, encoding=None, consume_line=trace.consume)
        assert out == payload and trace.events == 20000
        assert trace.consume(b"prefix" + line(8)) == b"prefix"


def test_file_hash_is_streamed(tmp_path, monkeypatch):
    path = tmp_path / "trace"
    path.write_bytes(b"abc")
    monkeypatch.setattr(Path, "read_bytes", lambda self: pytest.fail("whole-file read"))
    assert checkpoint.file_digest(path) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def test_dynamic_coverage_and_weighting():
    dump = " 4: 00000013\tnop\n 8: 0000000b\tseal5.cv.lw a1, (a2), -4\n c: 0000000b\tcv.mac a1, a2, a3\n"
    data = corev_dynamic.profile(dump, {"pc_hits": {"0x4": 2, "0x8": 3}, "instructions": 5, "scope": "run"})
    assert data["executed"] == {"cv.lw_ri_inc": 3}
    zero = corev_dynamic.profile(dump, {"pc_hits": {"0x4": 10}, "instructions": 10, "scope": "run"})
    result = corev_dynamic.summarize([data, zero])
    assert result["Dynamic Share"] == 3 / 15
    assert result["Effective Form Coverage"] == 1 / 2
    assert result["Effective Site Coverage"] == 1 / 4
    assert result["Catalog Coverage"] == 1 / 320
    assert result["Common Coverage"] == 1 / 311
    with pytest.raises(ValueError, match="missing"):
        corev_dynamic.profile(dump, {"pc_hits": {"0x10": 3}, "instructions": 3, "scope": "run"})


def test_cleanup_after_failure_to_publish_keeps_scratch(tmp_path, monkeypatch):
    run, platform = compile_run(tmp_path)
    monkeypatch.setattr(run, "_execute_stage", lambda stage: None)

    def publish(run, status):
        if status == "complete":
            raise OSError("no space")

    monkeypatch.setattr(checkpoint, "write", publish)
    with pytest.raises(OSError, match="no space"):
        run.execute_stage(RunStage.COMPILE)
    assert (platform.build_dir / "scratch").is_file()


def test_cleanup_error_does_not_invalidate_stage(tmp_path, monkeypatch):
    run, platform = compile_run(tmp_path)
    calls = []
    monkeypatch.setattr(checkpoint, "write", lambda _, status: calls.append(status))
    monkeypatch.setattr(run, "_execute_stage", lambda stage: 101)

    def fail(*args):
        raise OSError("busy directory")

    monkeypatch.setattr(platform, "cleanup_build_dir", fail)
    assert run.execute_stage(RunStage.COMPILE) == 101
    assert calls == ["running", "complete"]


def test_checkpoint_retains_selector_outputs(tmp_path, monkeypatch):
    run, platform = compile_run(tmp_path)

    def compile_stage(stage):
        path = platform.build_dir / "kernel.obj.isel.json"
        path.write_text('{"functions": ["f"]}')
        db = json.dumps([{"directory": str(platform.build_dir), "arguments": ["clang", "-o", "kernel.obj"]}])

        artifacts = [Artifact("compile_commands.json", content=db, fmt=ArtifactFormat.TEXT)]
        artifacts.extend(platform._selector_artifacts(db))
        run.artifacts_per_stage[stage] = {"default": artifacts}
        run.completed[stage] = True

    monkeypatch.setattr(run, "_execute_stage", compile_stage)
    run.execute_stage(RunStage.COMPILE)
    data = checkpoint.read(run.dir / "stage_checkpoints" / "compile.json")
    saved = data["artifacts"]["COMPILE"]["default"]
    assert {a["name"] for a in saved} == {"compile_commands.json", "00000-kernel.obj.isel.json"}
    assert all(Path(a["path"]).is_file() for a in saved)
    assert not platform.build_dir.exists()
