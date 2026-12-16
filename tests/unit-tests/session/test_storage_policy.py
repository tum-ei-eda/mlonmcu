# SPDX-License-Identifier: Apache-2.0
"""Checkpoint ordering, scratch ownership, and persistent diagnostics."""

import json
from pathlib import Path

import pytest

from mlonmcu.artifact import Artifact, ArtifactFormat
from mlonmcu.platform.mlif.mlif import MlifPlatform
from mlonmcu.session import checkpoint
from mlonmcu.session.run import Run, RunStage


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
