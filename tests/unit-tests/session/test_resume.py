# Copyright (c) 2026 TUM Department of Electrical and Computer Engineering.
# SPDX-License-Identifier: Apache-2.0
"""Persistent recovery through fresh contexts and real CLI/worker processes."""

from pathlib import Path
import subprocess
import sys

import pandas as pd
import pytest
import yaml

from mlonmcu.artifact import Artifact, ArtifactFormat
from mlonmcu.context.context import MlonMcuContext
from mlonmcu.session.run import RunInitializer
from mlonmcu.session.checkpoint import read

EXTENSION = """
from pathlib import Path
from mlonmcu.session.stage import Stage, StageResult, register_stage
from mlonmcu.artifact import Artifact, ArtifactFormat

@register_stage("recovery_source", override=True)
class Source(Stage):
    def execute(self, context):
        run = context.run
        with (run.dir / "calls.txt").open("a") as handle:
            handle.write(context.spec["id"] + "\\n")
        run.extra_value = "retained state"
        return StageResult({"default": [Artifact("model.bin", raw=b"model", fmt=ArtifactFormat.RAW,
                                                 flags=["model"], optional=True)]},
                           metrics={"default": {"Source": 42}})

    def checkpoint_state(self, run):
        return {"extra_value": run.extra_value}

    def restore_state(self, run, state):
        run.extra_value = state["extra_value"]

@register_stage("recovery_step", override=True)
class Step(Stage):
    def execute(self, context):
        run = context.run
        with (run.dir / "calls.txt").open("a") as handle:
            handle.write(context.spec["id"] + "\\n")
        assert run.extra_value == "retained state"
        if (run.dir.parent.parent / "fail").exists() and run.comment == "bad":
            run.extra_value = "uncommitted mutation"
            run.config["run.stage_subdirs"] = "invalid boolean"
            raise RuntimeError("temporary failure")
        if run.comment == "blocked" and Path(run.config["block_marker"]).exists():
            import time
            Path(run.config["block_marker"] + ".entered").touch()
            while True:
                time.sleep(0.1)
        if (run.dir.parent.parent / "interrupt").exists() and run.comment == "bad":
            raise KeyboardInterrupt("interrupted")
        source = context.source("data")
        result = StageResult()
        for variant, artifacts in context.inputs["data"].items():
            assert artifacts[0].raw == b"model"
            result.artifacts[variant] = [Artifact("model.bin", raw=artifacts[0].raw,
                                                 fmt=ArtifactFormat.RAW, flags=["model"])]
            result.parents[variant] = (source, variant)
            result.metrics[variant] = {"Step": 7}
        return result
"""

PIPELINE = [
    {"id": "load", "uses": "recovery_source"},
    {"id": "build", "uses": "recovery_step", "inputs": {"data": "load.model"}},
    {"id": "compile", "uses": "recovery_step", "inputs": {"data": "build.model"}},
    {"id": "run", "uses": "recovery_step", "inputs": {"data": "compile.model"}},
]


@pytest.fixture
def workspace(tmp_path):
    plugins = tmp_path / "plugins"
    plugins.mkdir()
    (plugins / "extensions.py").write_text(EXTENSION)
    (tmp_path / "results").mkdir()
    (tmp_path / "environment.yml").write_text(
        yaml.safe_dump(
            {
                "home": str(tmp_path),
                "paths": {key: str(tmp_path / key) for key in ("temp", "results", "plugins")},
                "vars": {"allow_extensions": True},
            }
        )
    )
    return tmp_path


def start(workspace, executor="thread_pool", until="load", comments=("good",), per_stage=False):
    with MlonMcuContext(path=workspace) as context:
        session = context.create_session(label="recovery", config={"session.executor": executor})
        with session:
            for comment in comments:
                session.add_run(RunInitializer(pipeline=PIPELINE, comment=comment, config={"run.stage_subdirs": True}))
            result = session.process_runs(until=until, context=context, export=True, per_stage=per_stage)
        return session.dir, result


def test_checkpoint_shares_storage_until_export_is_replaced(workspace):
    session, success = start(workspace)
    assert success
    run_dir = session / "runs/0"
    checkpoint = read(run_dir / "checkpoint.json")
    saved = Path(checkpoint["artifacts"]["LOAD"]["default"][0]["path"])
    exported = next((run_dir / "stages").rglob("model.bin"))
    assert exported.samefile(saved)

    Artifact("model.bin", raw=b"replacement", fmt=ArtifactFormat.RAW).export(exported)
    assert exported.read_bytes() == b"replacement"
    assert saved.read_bytes() == b"model"


def calls(directory, idx=0):
    return (directory / "runs" / str(idx) / "calls.txt").read_text().splitlines()


@pytest.mark.parametrize("executor,per_stage", [("thread_pool", False), ("thread_pool", True), ("process_pool", False)])
def test_resume_missing_stages_only(workspace, executor, per_stage):
    directory, success = start(workspace, executor=executor, per_stage=per_stage)
    assert success
    assert calls(directory) == ["load"]
    with MlonMcuContext(path=workspace) as context:
        resumed = context.get_session(resume=True)
        assert resumed.idx == 0
        assert resumed.dir == directory
        with resumed:
            assert resumed.process_runs(until="build", context=context, per_stage=per_stage, export=True)
    assert calls(directory) == ["load", "build"]
    with MlonMcuContext(path=workspace) as context:
        with context.get_session(resume=True) as resumed:
            assert resumed.process_runs(until="run", context=context, per_stage=per_stage, export=True)
    assert calls(directory) == ["load", "build", "compile", "run"]
    checkpoint = read(directory / "runs/0/checkpoint.json")
    assert checkpoint["completed"] == ["LOAD", "BUILD", "COMPILE", "RUN"]
    report = pd.read_csv(directory / "report.csv")
    assert report["Source"].tolist() == [42]
    assert report["Step"].tolist() == [7]
    # Resuming again cannot repeat completed stages.
    with MlonMcuContext(path=workspace) as context:
        with context.get_session(resume=True) as resumed:
            assert resumed.process_runs(until="run", context=context, per_stage=per_stage)
    assert calls(directory) == ["load", "build", "compile", "run"]


@pytest.mark.parametrize("executor,per_stage", [("thread_pool", False), ("thread_pool", True), ("process_pool", False)])
def test_retry_failed_only(workspace, executor, per_stage):
    with MlonMcuContext(path=workspace) as context:
        session = context.create_session(label="mixed", config={"session.executor": executor, "session.batch_size": 2})
        with session:
            (session.dir / "fail").touch()
            for comment in ("good", "bad"):
                session.add_run(RunInitializer(pipeline=PIPELINE, comment=comment))
            assert not session.process_runs(until="build", context=context, per_stage=per_stage, export=True)
        directory = session.dir
    assert calls(directory, 0) == ["load", "build"]
    assert calls(directory, 1) == ["load", "build"]
    # Resume keeps the failure and never retries it.
    with MlonMcuContext(path=workspace) as context:
        with context.get_session(resume=True) as session:
            assert not session.process_runs(until="run", context=context, per_stage=per_stage)
    assert calls(directory, 1) == ["load", "build"]
    (directory / "fail").unlink()
    with MlonMcuContext(path=workspace) as context:
        with context.get_session(retry=True) as session:
            assert session.process_runs(until="run", context=context, per_stage=per_stage, export=True)
    assert calls(directory, 0) == ["load", "build", "compile", "run"]
    assert calls(directory, 1) == ["load", "build", "build", "compile", "run"]
    report = pd.read_csv(directory / "report.csv")
    assert sorted(report["Run"]) == [0, 1]
    assert "Failing" not in report or not report["Failing"].fillna(False).any()
    with MlonMcuContext(path=workspace) as context:
        with pytest.raises(RuntimeError, match="No eligible runs"):
            context.get_session(retry=True)


def test_interruption_and_pending_run(workspace):
    with MlonMcuContext(path=workspace) as context:
        session = context.create_session()
        with session:
            (session.dir / "interrupt").touch()
            for comment in ("bad", "pending"):
                session.add_run(RunInitializer(pipeline=PIPELINE, comment=comment))
            with pytest.raises(KeyboardInterrupt):
                session.process_runs(until="run", context=context)
        directory = session.dir
    assert calls(directory) == ["load", "build"]
    (directory / "interrupt").unlink()
    with MlonMcuContext(path=workspace) as context:
        with context.get_session(retry=True) as session:
            assert session.process_runs(until="run", context=context)
    assert calls(directory) == ["load", "build", "build", "compile", "run"]
    assert calls(directory, 1) == ["load", "build", "compile", "run"]


def test_missing_or_old_checkpoints_never_replay(workspace):
    directory, _ = start(workspace)
    checkpoint = read(directory / "runs/0/checkpoint.json")
    artifact = Path(checkpoint["artifacts"]["LOAD"]["default"][0]["path"])
    original_payload = artifact.read_bytes()
    artifact.write_bytes(b"corrupt payload")
    with MlonMcuContext(path=workspace) as context:
        with context.get_session(resume=True) as session:
            with pytest.raises(RuntimeError, match="changed artifact"):
                session.process_runs(until="run", context=context)
    artifact.write_bytes(original_payload)
    artifact.unlink()
    with MlonMcuContext(path=workspace) as context:
        with context.get_session(resume=True) as session:
            with pytest.raises(RuntimeError, match="missing artifact"):
                session.process_runs(until="run", context=context)
    assert calls(directory) == ["load"]
    (directory / "runs/0/checkpoint.json").unlink()
    with MlonMcuContext(path=workspace) as context:
        with pytest.raises(RuntimeError, match="missing checkpoint"):
            context.get_session(retry=True)
    assert calls(directory) == ["load"]
    (directory / "session.yml").unlink()
    with MlonMcuContext(path=workspace) as context:
        with pytest.raises(RuntimeError, match="no persistent checkpoint"):
            context.get_session(resume=True)


@pytest.mark.parametrize("command", ["load", "build", "compile", "run", "execute"])
def test_cli_restores_in_fresh_process(workspace, command):
    directory, _ = start(workspace)
    result = subprocess.run(
        [sys.executable, "-m", "mlonmcu.cli.main", "flow", command, "--resume", "--home", str(workspace)],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    expected = {"load": ["load"], "build": ["load", "build"], "compile": ["load", "build", "compile"]}.get(
        command, ["load", "build", "compile", "run"]
    )
    assert calls(directory) == expected
    assert len(list((workspace / "temp/sessions").glob("[0-9]*"))) == 1


def test_partial_postprocess_is_restored_and_refreshed_only_when_needed(workspace):
    extension = workspace / "plugins/extensions.py"
    extension.write_text(extension.read_text() + """
@register_stage("recovery_summary", override=True)
class Summary(Stage):
    is_postprocess = True

    def execute(self, context):
        run = context.run
        with (run.dir / "calls.txt").open("a") as handle:
            handle.write("summary\\n")
        report = run.get_report()
        report.main_df["Summary"] = 99
        return StageResult(report=report)
""")
    pipeline = [*PIPELINE, {"id": "summary", "uses": "recovery_summary"}]
    with MlonMcuContext(path=workspace) as context:
        session = context.create_session(label="summary")
        with session:
            session.add_run(RunInitializer(pipeline=pipeline))
            assert session.process_runs(until="load", context=context, per_stage=True)
        directory = session.dir
    assert calls(directory) == ["load", "summary"]
    for endpoint, expected in [
        ("load", ["load", "summary"]),
        ("build", ["load", "summary", "build", "summary"]),
        ("build", ["load", "summary", "build", "summary"]),
    ]:
        with MlonMcuContext(path=workspace) as context:
            with context.get_session(resume=True) as session:
                assert session.process_runs(until=endpoint, context=context, per_stage=True)
        assert calls(directory) == expected
        assert pd.read_csv(directory / "report.csv")["Summary"].tolist() == [99]


def test_recovery_rejects_running_session_and_changed_configuration(workspace):
    directory, _ = start(workspace)
    with MlonMcuContext(path=workspace) as context:
        with context.get_session(resume=True):
            with pytest.raises(RuntimeError, match="while it is running"):
                context.get_session(retry=True)
    with MlonMcuContext(path=workspace) as context:
        with pytest.raises(ValueError, match="scheduling/session"):
            context.get_session(resume=True, config={"run.stage_subdirs": True})
        with pytest.raises(ValueError, match="original session directory"):
            context.get_session(resume=True, dest=workspace / "elsewhere")
        with pytest.raises(ValueError, match="mutually exclusive"):
            context.get_session(resume=True, retry=True)
        with pytest.raises(ValueError, match="thread_pool and process_pool"):
            context.get_session(resume=True, config={"session.executor": "rpc"})
    assert calls(directory) == ["load"]


def test_retry_after_initializer_failure(workspace, monkeypatch):
    original = RunInitializer.realize

    def fail(self, context=None):
        raise RuntimeError("initialization failed")

    monkeypatch.setattr(RunInitializer, "realize", fail)
    with MlonMcuContext(path=workspace) as context:
        session = context.create_session()
        with session:
            session.add_run(RunInitializer(pipeline=PIPELINE))
            with pytest.raises(RuntimeError, match="initialization failed"):
                session.process_runs(until="run", context=context)
        directory = session.dir
    monkeypatch.setattr(RunInitializer, "realize", original)
    result = subprocess.run(
        [sys.executable, "-m", "mlonmcu.cli.main", "flow", "run", "--retry", "--home", str(workspace)],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert calls(directory) == ["load", "build", "compile", "run"]


def test_thread_initializer_stage_recovery(workspace):
    with MlonMcuContext(path=workspace) as context:
        session = context.create_session(config={"session.use_init_stage": True})
        with session:
            for comment in ("good", "bad"):
                session.add_run(RunInitializer(pipeline=PIPELINE, comment=comment))
            (session.dir / "fail").touch()
            assert not session.process_runs(until="run", context=context, per_stage=True)
        directory = session.dir
    with MlonMcuContext(path=workspace) as context:
        with context.get_session(resume=True) as session:
            assert not session.process_runs(until="run", context=context, per_stage=True)
    assert calls(directory, 1) == ["load", "build"]
    assert len(pd.read_csv(directory / "report.csv")) == 2
    (directory / "fail").unlink()
    with MlonMcuContext(path=workspace) as context:
        with context.get_session(retry=True) as session:
            assert session.process_runs(until="run", context=context, per_stage=True)
    assert calls(directory, 0) == ["load", "build", "compile", "run"]
    assert calls(directory, 1) == ["load", "build", "build", "compile", "run"]


def test_variant_lineage_and_metrics_survive_resume(workspace):
    extension = workspace / "plugins/extensions.py"
    extension.write_text(extension.read_text() + """
@register_stage("recovery_split", override=True)
class Split(Stage):
    def execute(self, context):
        with (context.run.dir / "calls.txt").open("a") as handle:
            handle.write("split\\n")
        result = StageResult()
        for name, bits in [("int8", 8), ("int4", 4)]:
            result.artifacts[name] = [Artifact("model.bin", raw=b"model", fmt=ArtifactFormat.RAW, flags=["model"])]
            result.parents[name] = (context.source("model"), "default")
            result.metrics[name] = {"Bits": bits}
        return result
""")
    pipeline = [
        {"id": "source", "uses": "recovery_source"},
        {"id": "split", "uses": "recovery_split", "inputs": {"model": "source.model"}},
        {"id": "measure", "uses": "recovery_step", "inputs": {"data": "split.model"}},
    ]
    with MlonMcuContext(path=workspace) as context:
        session = context.create_session()
        with session:
            session.add_run(RunInitializer(pipeline=pipeline))
            assert session.process_runs(until="split", context=context)
        directory = session.dir
    with MlonMcuContext(path=workspace) as context:
        with context.get_session(resume=True) as session:
            assert session.process_runs(until="done", context=context)
    assert calls(directory) == ["source", "split", "measure"]
    report = pd.read_csv(directory / "report.csv")
    assert dict(zip(report["Sub"], report["Bits"])) == {"int8": 8, "int4": 4}
    assert report["Source"].tolist() == [42, 42]


def test_restored_archive_preserves_extracted_source_timestamps(tmp_path):
    import io
    import os
    import tarfile
    from mlonmcu.artifact import Artifact, ArtifactFormat

    data = io.BytesIO()
    with tarfile.open(fileobj=data, mode="w") as archive:
        item = tarfile.TarInfo("generated.c")
        content = b"int model(void) { return 1; }"
        item.size = len(content)
        archive.addfile(item, io.BytesIO(content))
    artifact = Artifact("code.tar", raw=data.getvalue(), fmt=ArtifactFormat.MLF)
    artifact.export(tmp_path, extract=True)
    source = tmp_path / "generated.c"
    os.utime(source, ns=(1234567890, 1234567890))
    artifact._checkpoint_restored = True
    artifact.export(tmp_path, extract=True)
    assert source.stat().st_mtime_ns == 1234567890
    source.unlink()
    artifact.export(tmp_path, extract=True)
    assert source.read_bytes() == content


def test_killed_process_preserves_pending_runs_across_resume_then_retry(workspace):
    import time

    marker = workspace / "block"
    marker.touch()
    initializer = workspace / "initializer.yml"
    initializer.write_text(
        yaml.safe_dump(
            {
                "runs": [
                    {
                        "pipeline": PIPELINE,
                        "comment": comment,
                        "config": {"runs_per_stage": False, "block_marker": str(marker)},
                    }
                    for comment in ("good", "blocked", "pending")
                ]
            }
        )
    )
    log_path = workspace / "interruption.log"
    with log_path.open("w") as log:
        process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "mlonmcu.cli.main",
                "flow",
                "run",
                "--initializer",
                str(initializer),
                "--home",
                str(workspace),
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        try:
            deadline = time.monotonic() + 10
            while (
                not marker.with_suffix(".entered").exists() and process.poll() is None and time.monotonic() < deadline
            ):
                time.sleep(0.02)
            assert marker.with_suffix(".entered").exists(), log_path.read_text()
        finally:
            if process.poll() is None:
                process.kill()
            process.wait(timeout=10)
    directory = workspace / "temp/sessions/0"
    assert calls(directory, 0) == ["load", "build", "compile", "run"]
    assert calls(directory, 1) == ["load", "build"]
    assert not (directory / "runs/2/calls.txt").exists()
    # Resume may retain unfinished runs, but it must not forget they need retry.
    with MlonMcuContext(path=workspace) as context:
        with context.get_session(resume=True) as session:
            assert not session.process_runs(until="run", context=context)
    assert not (directory / "runs/2/calls.txt").exists()
    marker.unlink()
    with MlonMcuContext(path=workspace) as context:
        with context.get_session(retry=True) as session:
            assert session.process_runs(until="run", context=context)
    assert calls(directory, 0) == ["load", "build", "compile", "run"]
    assert calls(directory, 1) == ["load", "build", "build", "compile", "run"]
    assert calls(directory, 2) == ["load", "build", "compile", "run"]
    assert sorted(pd.read_csv(directory / "report.csv")["Run"]) == [0, 1, 2]


def invoke(workspace, *arguments):
    from mlonmcu.cli.main import main

    assert main(["flow", *arguments, "--home", str(workspace)]) == 0


def write_plan(workspace, comment="original"):
    plan = workspace / "plan.yml"
    plan.write_text(yaml.safe_dump({"runs": [{"pipeline": PIPELINE, "comment": comment}]}))
    return plan


def session_directory(workspace, index):
    return workspace / "temp/sessions" / str(index)


def test_rerun_reloads_command_inputs_in_fresh_sessions(workspace, monkeypatch):
    monkeypatch.chdir(workspace)
    plan = write_plan(workspace)
    invoke(
        workspace,
        "execute",
        "--initializer",
        "plan.yml",
        "--until",
        "build",
        "--label",
        "baseline",
        "--parallel",
        "2",
        "-c",
        "custom=original",
        "run.stage_subdirs=True",
    )
    original = session_directory(workspace, 0)
    original_report = (original / "report.csv").read_bytes()
    assert calls(original) == ["load", "build"]
    # Rerun must use current feature implementations and reload the input YAML.
    plan.write_text(plan.read_text().replace("original", "edited"))
    plugin = workspace / "plugins/extensions.py"
    original_plugin_stat = plugin.stat()
    plugin.write_text(plugin.read_text().replace('"Source": 42', '"Source": 43'))
    import os

    os.utime(plugin, ns=(original_plugin_stat.st_atime_ns, original_plugin_stat.st_mtime_ns))
    (original / "runs/0/checkpoint.json").write_text("not a checkpoint")
    other_cwd = workspace / "elsewhere"
    other_cwd.mkdir()
    monkeypatch.chdir(other_cwd)
    invoke(workspace, "--rerun")
    assert Path.cwd() == other_cwd
    fresh = session_directory(workspace, 1)
    assert calls(fresh) == ["load", "build"]
    assert calls(original) == ["load", "build"]
    assert (original / "report.csv").read_bytes() == original_report
    report = pd.read_csv(fresh / "report.csv")
    assert report["Comment"].tolist() == ["edited"]
    assert report["Source"].tolist() == [43]
    command = yaml.safe_load((fresh / "command.yml").read_text())
    assert command["options"]["parallel"] == 2
    assert command["options"]["until"] == "build"
    assert command["cwd"] == str(workspace)
    assert (fresh / "label.txt").read_text() == "baseline_rerun_1"
    # Repeated reruns use a stable base label, not a growing chain of suffixes.
    invoke(workspace, "--rerun")
    assert (session_directory(workspace, 2) / "label.txt").read_text() == "baseline_rerun_2"
    invoke(
        workspace,
        "execute",
        "--rerun",
        "baseline",
        "--until",
        "run",
        "--parallel",
        "1",
        "-l",
        "changed",
        "-ccustom=overridden",
    )
    changed = session_directory(workspace, 3)
    assert calls(changed) == ["load", "build", "compile", "run"]
    config = read(changed / "runs/0/checkpoint.json")["config"]
    assert config["custom"] == "overridden"
    assert config["run.stage_subdirs"] == "True"
    assert yaml.safe_load((changed / "command.yml").read_text())["options"]["parallel"] == 1


def test_resume_and_rerun_select_nonlatest_session(workspace):
    plan = write_plan(workspace)
    invoke(workspace, "execute", "--initializer", str(plan), "--until", "load", "--label", "older")
    invoke(workspace, "execute", "--initializer", str(plan), "--until", "build", "--label", "newer")
    older, newer = (session_directory(workspace, index) for index in (0, 1))
    invoke(workspace, "compile", "--resume", "older")
    assert calls(older) == ["load", "build", "compile"]
    assert calls(newer) == ["load", "build"]
    with MlonMcuContext(path=workspace) as context:
        assert [session.idx for session in context.sessions] == [0, 1]
        assert context.find_session().idx == 1
    # The recorded command after resume is self-contained and reruns fresh.
    invoke(workspace, "--rerun", "0")
    assert calls(session_directory(workspace, 2)) == ["load", "build", "compile"]
    invoke(workspace, "run", "--resume", "--session", "1")
    assert calls(newer) == ["load", "build", "compile", "run"]
    assert calls(older) == ["load", "build", "compile"]


def test_retry_selects_older_failed_session(workspace):
    directory, _ = start(workspace, comments=("bad",))
    (directory / "fail").touch()
    with pytest.raises(SystemExit) as error:
        invoke(workspace, "run", "--resume", "0")
    assert error.value.code == 1
    assert calls(directory) == ["load", "build"]
    newer, _ = start(workspace)
    (directory / "fail").unlink()
    invoke(workspace, "run", "--retry", "--session", "0")
    assert calls(directory) == ["load", "build", "build", "compile", "run"]
    assert calls(newer) == ["load"]
    assert not (session_directory(workspace, 2)).exists()


def test_session_selectors_reject_ambiguous_and_unknown_labels(workspace):
    plan = write_plan(workspace)
    for _ in range(2):
        invoke(workspace, "load", "--initializer", str(plan), "--label", "duplicate")
    with MlonMcuContext(path=workspace) as context:
        with pytest.raises(RuntimeError, match="ambiguous.*0, 1"):
            context.find_session("duplicate")
        with pytest.raises(RuntimeError, match="No session matches"):
            context.get_session(resume=True, session=17)
        context.sessions[1].label = "0"
        assert context.find_session("0").idx == 0
        assert context.find_session("label:0").idx == 1
    with pytest.raises(RuntimeError, match="ambiguous"):
        invoke(workspace, "--rerun", "duplicate")
    with pytest.raises(ValueError, match="not both"):
        invoke(workspace, "run", "--resume", "0", "--session", "1")
    with pytest.raises(ValueError, match="requires"):
        invoke(workspace, "run", "--session", "0")
    assert not session_directory(workspace, 2).exists()


def test_custom_destinations_and_explicit_rerun_output(workspace):
    plan = write_plan(workspace)
    custom = workspace / "source-output"
    invoke(workspace, "build", "--initializer", str(plan), "--dest", str(custom), "--label", "custom")
    with MlonMcuContext(path=workspace) as context:
        assert context.find_session(0).dir == custom
    invoke(workspace, "--rerun", "custom")
    assert calls(custom) == ["load", "build"]
    assert calls(session_directory(workspace, 1)) == ["load", "build"]
    explicit = workspace / "fresh-output"
    invoke(workspace, "--rerun", "0", "--dest", str(explicit), "--label", "fresh")
    assert calls(explicit) == ["load", "build"]
    with MlonMcuContext(path=workspace) as context:
        assert context.find_session("fresh").dir == explicit
    with pytest.raises(ValueError, match="must be empty"):
        invoke(workspace, "--rerun", "0", "--dest", str(custom))
    assert not session_directory(workspace, 3).exists()
    invoke(workspace, "run", "--resume", "0")
    assert calls(custom) == ["load", "build", "compile", "run"]


def test_selected_sessions_survive_automatic_cleanup(workspace):
    plan = write_plan(workspace)
    for label in ("older", "newer"):
        invoke(workspace, "load", "--initializer", str(plan), "--label", label)
    environment = workspace / "environment.yml"
    config = yaml.safe_load(environment.read_text())
    config["cleanup"] = {"auto": True, "keep": 1}
    environment.write_text(yaml.safe_dump(config))
    invoke(workspace, "--rerun", "older")
    invoke(workspace, "build", "--resume", "older")
    assert calls(session_directory(workspace, 0)) == ["load", "build"]
    assert calls(session_directory(workspace, 1)) == ["load"]
    assert calls(session_directory(workspace, 2)) == ["load"]


def test_rerun_requires_recorded_cli_arguments(workspace):
    start(workspace)
    with pytest.raises(RuntimeError, match="no recorded CLI command"):
        invoke(workspace, "--rerun")
    assert not session_directory(workspace, 1).exists()


def test_failed_setup_command_can_be_rerun_by_label(workspace):
    # This intentionally incomplete environment has no model directories.
    with pytest.raises(KeyError, match="models"):
        invoke(workspace, "load", "unavailable-model", "--label", "setup-failure")
    source = session_directory(workspace, 0)
    assert (source / "command.yml").is_file()
    assert not (source / "session.yml").exists()
    with pytest.raises(KeyError, match="models"):
        invoke(workspace, "--rerun", "setup-failure")
    fresh = session_directory(workspace, 1)
    assert (fresh / "command.yml").is_file()
    assert (fresh / "label.txt").read_text() == "setup-failure_rerun_1"


def test_cli_modes_are_mutually_exclusive(workspace):
    from mlonmcu.cli.main import main

    with pytest.raises(SystemExit) as error:
        main(["flow", "run", "--rerun", "--retry", "--home", str(workspace)])
    assert error.value.code == 2
    assert not (workspace / "temp/sessions").exists()


def test_rerun_in_fresh_cli_process(workspace, monkeypatch):
    monkeypatch.chdir(workspace)
    write_plan(workspace)
    invoke(workspace, "execute", "--initializer", "plan.yml", "--until", "build", "--label", "from-process")
    result = subprocess.run(
        [sys.executable, "-m", "mlonmcu.cli.main", "flow", "--rerun", "from-process", "--home", str(workspace)],
        cwd=Path(__file__).resolve().parents[3],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert calls(session_directory(workspace, 1)) == ["load", "build"]
    assert calls(session_directory(workspace, 0)) == ["load", "build"]


def test_rerun_preserves_logging_and_can_disable_noop(workspace):
    import logging
    from mlonmcu.logging import get_logger, set_log_level

    plan = write_plan(workspace)
    try:
        invoke(workspace, "load", "--initializer", str(plan), "--noop", "--verbose", "--label", "dry")
        assert not (session_directory(workspace, 0) / "runs/0/calls.txt").exists()
        invoke(workspace, "--rerun")
        assert get_logger().level == logging.DEBUG
        assert not (session_directory(workspace, 1) / "runs/0/calls.txt").exists()
        invoke(workspace, "--rerun", "dry", "--no-noop", "--quiet")
        assert get_logger().level == logging.WARNING
        assert calls(session_directory(workspace, 2)) == ["load"]
    finally:
        set_log_level(logging.INFO)


def test_rerun_does_not_initialize_extensions_during_source_lookup(workspace):
    plugin = workspace / "plugins/extensions.py"
    plugin.write_text(plugin.read_text() + """
@register_stage("replay_once_only")
class Once(Source):
    pass
""")
    plan = workspace / "once.yml"
    plan.write_text(yaml.safe_dump({"runs": [{"pipeline": [{"id": "load", "uses": "replay_once_only"}]}]}))
    invoke(workspace, "load", "--initializer", str(plan))
    result = subprocess.run(
        [sys.executable, "-m", "mlonmcu.cli.main", "flow", "--rerun", "--home", str(workspace)],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert calls(session_directory(workspace, 1)) == ["load"]
