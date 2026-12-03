# Copyright (c) 2026 TUM Department of Electrical and Computer Engineering.
# SPDX-License-Identifier: Apache-2.0
"""Independent child snapshots, historical cutoffs and parent/child isolation."""

import json
from pathlib import Path
import shutil

import pandas as pd
import pytest
import yaml

from mlonmcu.context.context import MlonMcuContext
from mlonmcu.session.checkpoint import read
import test_resume as recovery
from test_resume import PIPELINE, calls, invoke, start, write_plan

workspace = recovery.workspace


@pytest.mark.parametrize("executor,per_stage", [("thread_pool", False), ("thread_pool", True), ("process_pool", False)])
def test_fork_copies_committed_work_and_survives_parent_removal(workspace, executor, per_stage):
    parent, _ = start(workspace, executor=executor, until="build", per_stage=per_stage)
    original_checkpoint = (parent / "runs/0/checkpoint.json").read_bytes()
    with MlonMcuContext(path=workspace) as context:
        with context.get_session(fork=0) as child:
            child_dir, child_id = child.dir, child.idx
            assert child_id == 1
            assert child_dir != parent
            assert child.parent["id"] == 0
            assert child.parent["policy"] == "copy"
            assert read(child_dir / "runs/0/checkpoint.json")["completed"] == ["LOAD", "BUILD"]
            assert child.process_runs(until="run", context=context, per_stage=per_stage, export=True)
    assert calls(child_dir) == ["compile", "run"]
    assert calls(parent) == ["load", "build"]
    assert (parent / "runs/0/checkpoint.json").read_bytes() == original_checkpoint
    assert (child_dir / "parent_report.csv").is_file()
    report = pd.read_csv(child_dir / "report.csv")
    assert report["Source"].tolist() == [42]
    assert report["Session"].tolist() == [child_id]
    shutil.rmtree(parent)
    with MlonMcuContext(path=workspace) as context:
        with context.get_session(resume=True, session=child_id) as child:
            assert child.parent["id"] == 0
            assert child.process_runs(until="run", context=context, per_stage=per_stage)
    assert calls(child_dir) == ["compile", "run"]


def test_historical_cutoff_restores_earlier_state(workspace):
    plugin = workspace / "plugins/extensions.py"
    plugin.write_text(plugin.read_text() + """
@register_stage("fork_late_mutation", override=True)
class LateMutation(Step):
    def execute(self, context):
        result = super().execute(context)
        context.run.extra_value = "late state"
        context.run.config["late_only"] = True
        return result
""")
    pipeline = [*PIPELINE[:-1], {**PIPELINE[-1], "uses": "fork_late_mutation"}]
    plan = workspace / "plan.yml"
    plan.write_text(yaml.safe_dump({"runs": [{"pipeline": pipeline}]}))
    invoke(workspace, "execute", "--initializer", str(plan), "--until", "run", "--label", "original")
    parent = workspace / "temp/sessions/0"
    assert read(parent / "runs/0/checkpoint.json")["extensions"]["LOAD"]["extra_value"] == "late state"
    with MlonMcuContext(path=workspace) as context:
        with context.get_session(fork="original", fork_until="build", config={"custom": "branch"}) as child:
            snapshot = read(child.dir / "runs/0/checkpoint.json")
            assert snapshot["completed"] == ["LOAD", "BUILD"]
            assert snapshot["extensions"]["LOAD"]["extra_value"] == "retained state"
            assert "late_only" not in snapshot["config"]
            assert snapshot["config"]["custom"] == "branch"
            assert child.process_runs(until="run", context=context)
            child_dir = child.dir
    assert calls(child_dir) == ["compile", "run"]
    assert calls(parent) == ["load", "build", "compile", "run"]


def test_external_path_artifacts_and_extension_paths_are_materialized(workspace):
    external = workspace / "external.bin"
    plugin = workspace / "plugins/extensions.py"
    plugin.write_text(plugin.read_text() + """
@register_stage("fork_external", override=True)
class External(Stage):
    def execute(self, context):
        run = context.run
        path = Path(run.config["external_file"])
        path.write_bytes(b"outside parent")
        run.file_reference = path
        run.config["embedded"] = "-I" + str(run.dir) + "/include"
        return StageResult({"default": [Artifact("external.bin", path=path, fmt=ArtifactFormat.PATH, flags=["model"])]})

    def checkpoint_state(self, run):
        return {"file": run.file_reference}

    def restore_state(self, run, state):
        run.file_reference = state["file"]

@register_stage("fork_consume", override=True)
class Consume(Stage):
    def execute(self, context):
        item = context.inputs["data"]["default"][0]
        assert item.path == context.run.file_reference == Path(context.run.config["external_file"])
        assert item.path.read_bytes() == b"outside parent"
        assert str(context.run.dir) in context.run.config["embedded"]
        return StageResult({"default": [Artifact("done.txt", content="done", fmt=ArtifactFormat.TEXT)]},
                           parents={"default": (context.source("data"), "default")})
""")
    plan = workspace / "plan.yml"
    plan.write_text(
        yaml.safe_dump(
            {
                "runs": [
                    {
                        "config": {"external_file": str(external)},
                        "pipeline": [
                            {"id": "load", "uses": "fork_external"},
                            {"id": "run", "uses": "fork_consume", "inputs": {"data": "load.model"}},
                        ],
                    }
                ]
            }
        )
    )
    invoke(workspace, "load", "--initializer", str(plan))
    with MlonMcuContext(path=workspace) as context:
        with context.get_session(fork=0) as child:
            snapshot = read(child.dir / "runs/0/checkpoint.json")
            copied = Path(snapshot["artifacts"]["LOAD"]["default"][0]["path"])
            assert copied.is_relative_to(child.dir)
            assert not copied.samefile(external)
            external.write_bytes(b"parent source changed")
            assert copied.read_bytes() == b"outside parent"
            assert child.process_runs(until="run", context=context)


def test_fork_retries_only_uncommitted_parent_steps(workspace):
    parent, _ = start(workspace, comments=("bad",))
    (parent / "fail").touch()
    with MlonMcuContext(path=workspace) as context:
        with context.get_session(resume=True) as session:
            assert not session.process_runs(until="run", context=context)
    assert calls(parent) == ["load", "build"]
    with MlonMcuContext(path=workspace) as context:
        with context.get_session(fork=0) as child:
            child_dir = child.dir
            assert child.process_runs(until="run", context=context)
    assert calls(child_dir) == ["build", "compile", "run"]
    assert calls(parent) == ["load", "build"]


def test_invalid_fork_does_not_allocate_a_child(workspace):
    parent, _ = start(workspace)
    with MlonMcuContext(path=workspace) as context:
        with pytest.raises(RuntimeError, match="not completed"):
            context.get_session(fork=0, fork_until="build")
        with pytest.raises(ValueError, match="require.*fork-until"):
            context.get_session(fork=0, config={"run.profile_stages": True})
        with pytest.raises(ValueError, match="separate"):
            context.get_session(fork=0, dest=parent / "child")
        with pytest.raises(ValueError, match="mutually exclusive"):
            context.get_session(fork=0, resume=True)
        with context.get_session(resume=True, session=0):
            with pytest.raises(RuntimeError, match="while it is running"):
                context.get_session(fork=0)
        assert len(context.sessions) == 1
    snapshot = read(parent / "runs/0/checkpoint.json")
    artifact = Path(snapshot["artifacts"]["LOAD"]["default"][0]["path"])
    artifact.write_bytes(b"changed")
    with MlonMcuContext(path=workspace) as context:
        with pytest.raises(RuntimeError, match="changed artifact"):
            context.get_session(fork=0)
        assert len(context.sessions) == 1


def test_incomplete_copy_is_never_silently_retried(workspace, monkeypatch):
    start(workspace)
    original = shutil.copy2

    def fail(*args, **kwargs):
        raise OSError("copy failed")

    monkeypatch.setattr(shutil, "copy2", fail)
    with MlonMcuContext(path=workspace) as context:
        with pytest.raises(OSError, match="copy failed"):
            context.get_session(fork=0)
    failed = workspace / "temp/sessions/1"
    assert (failed / "fork_incomplete").exists()
    monkeypatch.setattr(shutil, "copy2", original)
    with MlonMcuContext(path=workspace) as context:
        with pytest.raises(RuntimeError, match="incomplete fork"):
            context.get_session(retry=True, session=1)
        with pytest.raises(RuntimeError, match="incomplete fork"):
            context.get_session(fork=1)
        with context.get_session(fork=0) as child:
            assert child.idx == 2
            assert child.process_runs(until="build", context=context)


def test_cli_fork_and_rerun_child_have_different_reuse_semantics(workspace):
    plan = write_plan(workspace)
    invoke(workspace, "execute", "--initializer", str(plan), "--until", "run", "--label", "original")
    invoke(
        workspace,
        "execute",
        "--fork",
        "original",
        "--fork-until",
        "build",
        "--until",
        "run",
        "--label",
        "branch",
        "-c",
        "custom=child",
    )
    child = workspace / "temp/sessions/1"
    assert calls(child) == ["compile", "run"]
    command = yaml.safe_load((child / "command.yml").read_text())
    assert command["options"]["fork"] is False
    assert command["options"]["fork_until"] is None
    invoke(workspace, "--rerun", "branch")
    assert calls(workspace / "temp/sessions/2") == ["load", "build", "compile", "run"]
    assert calls(workspace / "temp/sessions/0") == ["load", "build", "compile", "run"]


def test_fork_of_fork_preserves_history_and_provenance(workspace):
    parent, _ = start(workspace, until="run")
    with MlonMcuContext(path=workspace) as context:
        with context.get_session(fork=0, fork_until="build") as child:
            assert child.process_runs(until="compile", context=context)
            child_dir = child.dir
        with context.get_session(fork=1, fork_until="load") as grandchild:
            grandchild_dir = grandchild.dir
            assert grandchild.parent["id"] == 1
            assert grandchild.label == "recovery_fork_2"
            assert grandchild.process_runs(until="run", context=context)
    assert calls(grandchild_dir) == ["build", "compile", "run"]
    shutil.rmtree(parent)
    shutil.rmtree(child_dir)
    with MlonMcuContext(path=workspace) as context:
        with context.get_session(resume=True, session=2) as grandchild:
            assert grandchild.process_runs(until="run", context=context)
    assert calls(grandchild_dir) == ["build", "compile", "run"]


def test_inherited_exports_exist_before_extension_restore_hooks(workspace):
    plugin = workspace / "plugins/extensions.py"
    plugin.write_text(plugin.read_text() + """
@register_stage("fork_metadata_source", override=True)
class MetadataSource(Source):
    def execute(self, context):
        result = super().execute(context)
        context.run.side_reference = context.run.dir / "side.txt"
        result.artifacts["default"].append(Artifact("side.txt", content="metadata", fmt=ArtifactFormat.TEXT))
        return result

    def checkpoint_state(self, run):
        return {**super().checkpoint_state(run), "side": run.side_reference}

    def restore_state(self, run, state):
        super().restore_state(run, state)
        run.side_reference = state["side"]
        assert run.side_reference.read_text() == "metadata"
""")
    plan = workspace / "plan.yml"
    pipeline = [{**PIPELINE[0], "uses": "fork_metadata_source"}, *PIPELINE[1:]]
    plan.write_text(yaml.safe_dump({"runs": [{"pipeline": pipeline}]}))
    invoke(workspace, "load", "--initializer", str(plan))
    with MlonMcuContext(path=workspace) as context:
        with context.get_session(fork=0) as child:
            child_dir = child.dir
            shutil.rmtree(workspace / "temp/sessions/0")
            assert child.process_runs(until="build", context=context)
    assert calls(child_dir) == ["build"]
    assert (child_dir / "runs/0/side.txt").read_text() == "metadata"


def test_cached_reports_are_copied_and_refreshed_in_child(workspace):
    plugin = workspace / "plugins/extensions.py"
    plugin.write_text(plugin.read_text() + """
@register_stage("fork_summary", override=True)
class Summary(Stage):
    is_postprocess = True

    def execute(self, context):
        run = context.run
        with (run.dir / "calls.txt").open("a") as handle:
            handle.write("summary\\n")
        report = run.get_report()
        report.pre_df["Session"] = int(run.dir.parent.parent.name)
        report.main_df["Summary"] = 99
        return StageResult(report=report)
""")
    plan = workspace / "plan.yml"
    plan.write_text(yaml.safe_dump({"runs": [{"pipeline": [*PIPELINE, {"id": "summary", "uses": "fork_summary"}]}]}))
    invoke(workspace, "load", "--initializer", str(plan))
    with MlonMcuContext(path=workspace) as context:
        with context.get_session(fork=0) as child:
            child_dir = child.dir
            report = json.loads(read(child_dir / "runs/0/checkpoint.json")["report"]["pre_df"])
            assert report["data"][0][report["columns"].index("Session")] == child.idx
            assert child.process_runs(until="load", context=context)
            assert not (child_dir / "runs/0/calls.txt").exists()
            assert pd.read_csv(child_dir / "report.csv")["Summary"].tolist() == [99]
            assert child.process_runs(until="build", context=context)
    assert calls(child_dir) == ["build", "summary"]
    report = pd.read_csv(child_dir / "report.csv")
    assert report["Summary"].tolist() == [99]
    assert report["Session"].tolist() == [1]
    assert calls(workspace / "temp/sessions/0") == ["load", "summary"]


def test_old_parent_without_history_allows_default_but_not_earlier_cutoff(workspace):
    parent, _ = start(workspace, until="run")
    shutil.rmtree(parent / "runs/0/stage_checkpoints")
    with MlonMcuContext(path=workspace) as context:
        with context.get_session(fork=0) as child:
            assert child.process_runs(until="run", context=context)
            assert not (child.dir / "runs/0/calls.txt").exists()
        with pytest.raises(RuntimeError, match="historical stage checkpoint"):
            context.get_session(fork=0, fork_until="build")
        assert len(context.sessions) == 2


def test_nop_cutoff_inherits_no_executed_stages(workspace):
    parent, _ = start(workspace, until="run")
    with MlonMcuContext(path=workspace) as context:
        with context.get_session(fork=0, fork_until="nop") as child:
            assert read(child.dir / "runs/0/checkpoint.json")["completed"] == []
            child_dir = child.dir
            assert child.process_runs(until="run", context=context)
    assert calls(child_dir) == ["load", "build", "compile", "run"]
    assert calls(parent) == ["load", "build", "compile", "run"]
