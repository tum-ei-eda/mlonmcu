# SPDX-License-Identifier: Apache-2.0
"""Exercise the CLI, local schedulers and a reader attached during a write."""

import json
import os
from pathlib import Path
import socket
from types import SimpleNamespace

import pytest
import yaml

from mlonmcu.cli.main import main
from mlonmcu.cli import monitor
from mlonmcu.session.monitor import EventLog, Host, SessionState


@pytest.fixture
def workspace(tmp_path):
    plugins = tmp_path / "plugins"
    plugins.mkdir()
    (plugins / "extensions.py").write_text("""
from mlonmcu.session.stage import Stage, StageResult, register_stage

@register_stage("monitor_test", override=True)
class TestStage(Stage):
    def execute(self, context):
        if context.spec["id"] == "convert" and context.run.comment == "bad":
            raise ValueError("synthetic failure")
        return StageResult({"default": []}, metrics={"default": {"Count": 1}})
""")
    (tmp_path / "results").mkdir()
    (tmp_path / "environment.yml").write_text(
        yaml.safe_dump(
            {
                "home": str(tmp_path),
                "paths": {name: str(tmp_path / name) for name in ("plugins", "temp", "results")},
                "vars": {"allow_extensions": True},
            }
        )
    )
    return tmp_path


def flow(home, comments, *args):
    plan = home / "plan.yml"
    pipeline = [{"id": name, "uses": "monitor_test"} for name in ("source", "convert", "finalize")]
    plan.write_text(yaml.safe_dump({"runs": [{"pipeline": pipeline, "comment": c} for c in comments]}))
    return main(["flow", "execute", "--home", str(home), "--initializer", str(plan), "--parallel", "2", *args])


def snapshot(path):
    state = SessionState()
    with path.open("rb") as stream:
        state.read(stream)
    return state


@pytest.mark.parametrize("executor,per_stage", [("thread_pool", 1), ("thread_pool", 0), ("process_pool", 0)])
def test_parallel_session(workspace, executor, per_stage, capsys, monkeypatch):
    if executor == "process_pool":
        import threading
        from mlonmcu.session.schedule import ProcessPoolSessionExecutor

        submit = ProcessPoolSessionExecutor.submit_runs

        def check_sampler(*args, **kwargs):
            assert all(t.name != "mlonmcu-monitor" for t in threading.enumerate())
            return submit(*args, **kwargs)

        monkeypatch.setattr(ProcessPoolSessionExecutor, "submit_runs", check_sampler)

    assert (
        flow(
            workspace,
            ["a", "b", "c"],
            "--monitor",
            "--monitor-disk",
            str(workspace),
            "--monitor-disk",
            str(workspace.parent),
            "--until",
            "convert",
            "--progress",
            "-c",
            "session.executor=" + executor,
            "session.batch_size=2",
            f"runs_per_stage={per_stage}",
        )
        == 0
    )
    journal = workspace / "temp/sessions/0/monitor.jsonl"
    content = journal.read_bytes()
    records = [json.loads(line) for line in content.splitlines()]
    assert records[-1]["event"] == "end"
    assert sum(r["event"] == "start" for r in records) == 6
    state = snapshot(journal)
    counts, stages, active, failures = state.summary()
    assert state.phase == "finished"
    assert counts == {"passed": 3}
    assert list(stages) == ["SOURCE", "CONVERT"]
    assert stages["CONVERT"]["complete"] == stages["CONVERT"]["total"] == 3
    assert not active and not failures
    assert len(state.host["disks"]) == 1
    assert state.host["ram_total"] >= state.host["ram"] > 0
    capsys.readouterr()
    for selector in (["--session", "0"], ["--latest"], ["--file", str(journal)]):
        assert main(["monitor", "--home", str(workspace), *selector]) == 0
        text = capsys.readouterr().out
        assert "3/3" in text and "CONVERT" in text and "Δ used" in text and "\033" not in text
    assert journal.read_bytes() == content


def test_failure_with_custom_destination(workspace):
    dest = workspace / "external"
    with pytest.raises(SystemExit) as exc:
        flow(workspace, ["ok", "bad"], "--monitor", "--dest", str(dest))
    assert exc.value.code == 1
    state = snapshot(dest / "monitor.jsonl")
    counts, stages, active, failed = state.summary()
    assert counts == {"passed": 1, "failed": 1}
    assert stages["CONVERT"]["failed"] == 1 and stages["FINALIZE"]["complete"] == 1
    assert failed[0][0] == 1 and failed[0][1].stage == "CONVERT" and not active
    assert not state.host["disks"]
    with pytest.raises(SystemExit) as exc:
        main(["monitor", "--session", "0", "--home", str(workspace)])
    assert exc.value.code == 1


def test_progress_alone_does_not_record(workspace):
    assert flow(workspace, ["a"], "--progress") == 0
    assert not (workspace / "temp/sessions/0/monitor.jsonl").exists()


def test_reader_attaches_before_stages_and_waits_for_complete_lines(tmp_path, monkeypatch, capsys):
    path = tmp_path / "monitor.jsonl"
    log = EventLog(path)
    log.emit(
        "session",
        session=3,
        label="test",
        workers=2,
        executor="thread_pool",
        until="RUN",
        total=2,
        host=socket.gethostname(),
        pid=os.getpid(),
    )
    for idx in (0, 1):
        log.emit("plan", run=idx, stages=["COMPILE", "RUN"], completed=[], model=f"m{idx}", target="etiss")
    log.emit("start", run=0, stage="COMPILE")
    log.emit("complete", run=0, stage="COMPILE")
    log.emit("start", run=0, stage="RUN")
    log.emit("start", run=1, stage="COMPILE")
    with path.open("a") as out:
        out.write('{"event":"complete","time":1,"run":0')

    def next_poll(_):
        text = capsys.readouterr().out
        assert "running 2" in text and "#0" in text and "etiss" in text and "m1" in text
        with path.open("a") as out:
            out.write(',"stage":"RUN"}\n')
        log.emit("failed", run=1, stage="COMPILE")
        log.emit("end", status="failed")

    monkeypatch.setattr(monitor.time, "sleep", next_poll)
    assert monitor.follow(path) == "failed"
    text = capsys.readouterr().out
    assert "passed 1" in text and "failed 1" in text


def test_storage_baseline_and_distinct_devices(monkeypatch, tmp_path):
    from mlonmcu.session import monitor as events

    dirs = [tmp_path / name for name in ("one", "alias", "two")]
    for path in dirs:
        path.mkdir()
    stat = Path.stat

    def device(path, *args, **kwargs):
        if path in dirs:
            return SimpleNamespace(st_dev=int(path == dirs[-1]))
        return stat(path, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", device)
    values = iter((10, 20, 15, 16))
    monkeypatch.setattr(
        events.shutil, "disk_usage", lambda path: SimpleNamespace(used=next(values), total=100, free=50)
    )
    disks = Host(dirs).sample()["disks"]
    assert [disk["delta"] for disk in disks] == [5, -4]


def test_terminal_redraws_when_worker_starts(tmp_path, monkeypatch, capsys):
    pytest.importorskip("rich")
    monkeypatch.setattr("sys.stdout.isatty", lambda: True)
    monkeypatch.setenv("TERM", "xterm-256color")
    monkeypatch.setenv("COLUMNS", "96")
    monkeypatch.setenv("LINES", "35")
    path = tmp_path / "monitor.jsonl"
    log = EventLog(path)
    log.emit(
        "session",
        session=1,
        label="[demo]",
        executor="thread_pool",
        workers=1,
        until="RUN",
        total=1,
        host=socket.gethostname(),
        pid=os.getpid(),
    )
    log.emit("resources", **Host([tmp_path]).sample())
    polls = iter(("before", "after"))

    def advance(_):
        frame = capsys.readouterr().out
        assert "Host resources" in frame and "Storage" in frame
        if next(polls) == "before":
            assert "Active runs" not in frame
            log.emit("plan", run=0, stages=["RUN"], completed=[], model="2mm", target="etiss")
            log.emit("start", run=0, stage="RUN")
        else:
            assert "Active runs" in frame and "Pipeline" in frame and "2mm" in frame
            assert "\033[1A" in frame
            log.emit("complete", run=0, stage="RUN")
            log.emit("end", status="finished")

    monkeypatch.setattr(monitor.time, "sleep", advance)
    assert monitor.follow(path) == "finished"
    assert "finished" in capsys.readouterr().out


def test_interrupted_writer_and_snapshot(tmp_path, monkeypatch, capsys):
    path = tmp_path / "monitor.jsonl"
    log = EventLog(path)
    log.emit(
        "session",
        session=1,
        label="test",
        executor="thread_pool",
        workers=1,
        until="RUN",
        total=1,
        host=socket.gethostname(),
        pid=os.getpid(),
    )
    log.emit("start", run=0, stage="RUN")
    assert monitor.follow(path, once=True) == "initializing"
    monkeypatch.setattr(monitor.psutil, "pid_exists", lambda pid: False)
    assert monitor.follow(path) == "interrupted"
    assert "interrupted 1" in capsys.readouterr().out


def test_noop_records_skipped_runs(workspace):
    assert flow(workspace, ["a", "b"], "--monitor", "--noop") == 0
    state = snapshot(workspace / "temp/sessions/0/monitor.jsonl")
    assert state.summary()[0] == {"skipped": 2}
