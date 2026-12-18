# SPDX-License-Identifier: Apache-2.0
"""Small, append-only session events shared by local workers and read-only viewers."""

from collections import Counter
from dataclasses import dataclass, field
import json
import logging
import os
from pathlib import Path
import shutil
import socket
import time
import threading

import psutil

logger = logging.getLogger("mlonmcu")


@dataclass
class EventLog:
    """Pass only a path to workers. Each local O_APPEND write contains one full JSON line."""

    path: Path

    def emit(self, event, **fields):
        try:
            record = dict(time=time.time(), event=event, **fields)
            with self.path.open("ab", buffering=0) as stream:
                stream.write((json.dumps(record, default=str) + "\n").encode())
        except (OSError, ValueError, TypeError) as exc:
            # Running out of monitoring space must not fail the run or its checkpoint.
            if not getattr(self, "_warned", False):
                logger.warning("Cannot record monitor events in %s: %s", self.path, exc)
                self._warned = True

    def plan(self, run, until):
        """Use the realized pipeline, including optional and partial-run postprocessing."""
        from .schedule import _used_stages

        try:
            stages = _used_stages([run], until, merge_order=False)
            self.emit(
                "plan",
                run=run.idx,
                model=getattr(run.model, "name", None),
                target=getattr(run.target, "name", None),
                stages=[stage.name for stage in stages],
                completed=[stage.name for stage in stages if run.completed.get(stage)],
                skipped=getattr(run, "_skip_processing", False),
                failed=run.failed_stage if run.failing else None,
            )
        except Exception:
            logger.warning("Unable to describe monitored run %s", run.idx, exc_info=True)


@dataclass
class SessionMonitor:
    """The coordinator owns the sampler. Only the event writer travels to workers."""

    log: EventLog
    sampler: threading.Thread
    status: str = "failed"

    def start_sampling(self):
        if self.sampler.ident is None:
            self.sampler.start()


class Host:
    """Sample the coordinator host and only the explicitly requested filesystems."""

    def __init__(self, paths):
        self.disks = {}
        for path in paths:
            path = Path(path).resolve()
            device = path.stat().st_dev
            if device not in self.disks:
                self.disks[device] = (path, shutil.disk_usage(path).used)
        self.cpu_peak = self.ram_peak = 0
        self.previous = None

    def sample(self):
        # The first and last samples and periodic updates may be on different threads.
        times = psutil.cpu_times()
        total = sum(times) - getattr(times, "guest", 0) - getattr(times, "guest_nice", 0)
        idle = times.idle + getattr(times, "iowait", 0)
        cpu = None
        if self.previous and total > self.previous[0]:
            cpu = max(0, min(100, 100 * (1 - (idle - self.previous[1]) / (total - self.previous[0]))))
            self.cpu_peak = max(self.cpu_peak, cpu)
        self.previous = total, idle
        ram = psutil.virtual_memory()
        used = ram.total - ram.available
        self.ram_peak = max(self.ram_peak, used)
        disks = []
        for path, baseline in self.disks.values():
            try:
                usage = shutil.disk_usage(path)
                disks.append(
                    dict(
                        path=str(path), used=usage.used, total=usage.total, free=usage.free, delta=usage.used - baseline
                    )
                )
            except OSError:
                disks.append(dict(path=str(path), unavailable=True))
        return dict(
            cpu=cpu,
            cpu_peak=self.cpu_peak,
            ram=used,
            ram_total=ram.total,
            ram_peak=self.ram_peak,
            load=os.getloadavg()[0],
            disks=disks,
        )


@dataclass
class RunStatus:
    model: str = ""
    target: str = ""
    stages: list = field(default_factory=list)
    completed: set = field(default_factory=set)
    state: str = "pending"
    stage: str = ""
    since: float = 0


class SessionState:
    """Reduce a journal incrementally, retaining one state per run and the latest host sample."""

    def __init__(self):
        self.session = {}
        self.runs = {}
        self.host = {}
        self.phase = "initializing"
        self.finished = None
        self.updated = 0

    def read(self, stream):
        while True:
            position = stream.tell()
            line = stream.readline()
            if not line.endswith(b"\n"):
                stream.seek(position)
                return
            try:
                self.update(json.loads(line))
            except (ValueError, KeyError, TypeError):
                logger.warning("Ignoring invalid monitor event at byte %s", position)

    def update(self, record):
        event = record["event"]
        self.updated = record["time"]
        if event == "session":
            self.session = record
            self.runs = {idx: RunStatus() for idx in range(record["total"])}
        elif event == "resources":
            self.host = record
        elif event == "phase":
            self.phase = record["name"]
        elif event == "end":
            self.phase = record["status"]
            self.finished = self.updated
            for run in self.runs.values():
                if run.state == "running":
                    run.state = "interrupted"
                elif run.state == "pending" and self.phase == "skipped":
                    run.state = "skipped"
        elif "run" in record:
            run = self.runs[record["run"]]
            if event == "plan":
                run.model = record.get("model") or "-"
                run.target = record.get("target") or "-"
                run.stages = record["stages"]
                run.completed = set(record["completed"])
                if record.get("failed"):
                    run.state, run.stage = "failed", record["failed"]
                elif record.get("skipped"):
                    run.state = "skipped"
            elif event == "start":
                run.stage = record["stage"]
                run.completed.discard(run.stage)
                run.state, run.since = "running", self.updated
            elif event == "complete":
                run.completed.add(record["stage"])
                run.state = "passed" if run.completed.issuperset(run.stages) else "pending"
            elif event == "failed":
                run.state = "failed"
                run.stage = record.get("stage") or run.stage or "worker"
            elif event == "passed" and run.state not in ("failed", "skipped"):
                run.state = "passed"

    def summary(self):
        counts = Counter()
        stages = {}
        active = []
        failures = []
        for idx, run in self.runs.items():
            counts[run.state] += 1
            if run.state == "running":
                active.append((idx, run))
            if run.state in ("failed", "interrupted"):
                failures.append((idx, run))
            for stage in run.stages:
                row = stages.setdefault(stage, Counter())
                row["total"] += 1
                row["complete"] += stage in run.completed
                if run.stage == stage and run.state in ("running", "failed", "interrupted"):
                    row[run.state] += 1
        return counts, stages, active, failures


def start_session(session, until, workers):
    path = session.dir / "monitor.jsonl"
    log = EventLog(path)
    # A resumed invocation gets a new journal. A viewer already attached to the old
    # file can still read its final event.
    temporary = path.with_suffix(".jsonl.tmp")
    temporary.write_bytes(b"")
    EventLog(temporary).emit(
        "session",
        session=session.idx,
        label=session.label,
        until=getattr(until, "name", str(until)),
        total=len(session.runs),
        workers=workers,
        executor=session.executor,
        pid=os.getpid(),
        host=socket.gethostname(),
    )
    temporary.replace(path)
    return log
