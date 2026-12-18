#
# Copyright (c) 2022 TUM Department of Electrical and Computer Engineering.
#
# This file is part of MLonMCU.
# See https://github.com/tum-ei-eda/mlonmcu.git for further info.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
"""Definition of a MLonMCU Run which represents a set of benchmarks in a session."""

import os
import shutil
import tempfile
from typing import Optional, Union
from datetime import datetime
from enum import Enum
from pathlib import Path

import filelock
import yaml

from mlonmcu.session.run import Run, RunInitializer, RunResult
from mlonmcu.logging import get_logger
from mlonmcu.report import Report
from mlonmcu.config import ConfigTracker, Configurable, cfg, filter_config, str2bool

from .run import RunStage
from .rpc import RemoteConfig
from .schedule import SessionScheduler

logger = get_logger()  # TODO: rename to get_mlonmcu_logger


class SessionStatus(Enum):  # TODO: remove?
    """Status type for a session."""

    CREATED = 0
    OPEN = 1
    CLOSED = 2
    ERROR = 3


class Session(Configurable):
    """A session which wraps around multiple runs in a context."""

    report_fmt = cfg("csv", cast=str)
    executor = cfg("thread_pool", cast=str)
    use_init_stage = cfg(False, cast=str2bool)
    cleanup = cfg(False, cast=str2bool)
    keep_failed = cfg(True, cast=str2bool)
    cleanup_runs = cfg(False, cast=str2bool)
    ccache_cleanup = cfg(False, cast=str2bool)
    shuffle = cfg(False, cast=str2bool)
    batch_size = cfg(1, cast=int)
    parallel_jobs = cfg(1, cast=int)
    rpc_tracker = cfg(None)
    rpc_key = cfg(None)
    rpc_artifacts = cfg("none")

    def __init__(self, label=None, idx=None, archived=False, dest=None, config=None):
        self.timestamp = datetime.now().strftime("%Y%m%dT%H%M%S")
        self.label = (
            label if isinstance(label, str) and len(label) > 0 else ("unnamed" + "_" + self.timestamp)
        )  # TODO: decide if named sessions should also get a timestamp?
        self.idx = idx
        self.config = config if config else {}
        self.config = filter_config(self.config, "session", self.DEFAULTS, set(), set())
        self.status = SessionStatus.CREATED
        self.opened_at = None
        self.closed_at = None
        self.runs = []
        self.results = []
        self._warned_unused_config = False
        self.report = None
        self.next_run_idx = 0
        self.archived = archived
        self.dir = Path(dest) if dest is not None else None
        self.tempdir = None
        self.session_lock = None

    @property
    def runs_dir(self):
        return None if self.dir is None else (self.dir / "runs")

    def __enter__(self):
        if self.active:
            return self
        if self.archived:
            logger.warning("Opening an already archived session is not recommended")
        else:
            self.open()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.active:
            self.close()

    @property
    def prefix(self):
        """get prefix property."""
        return f"[session-{self.idx}] " if self.idx else ""

    # @property
    # def process_pool(self):
    #     """get process_pool property."""
    #     value = self.config["process_pool"]
    #     return str2bool(value) if not isinstance(value, (bool, int)) else value

    @property
    def needs_initializer(self):
        """TODO"""
        return self.executor in ["process_pool", "cmdline", "context", "rpc"] or self.use_init_stage

    def create_run(self, *args, **kwargs):
        """Factory method to create a run and add it to this session."""
        idx = len(self.runs)
        logger.debug("Creating a new run with id %s", idx)
        if self.needs_initializer:
            run = RunInitializer(*args, idx=idx, **kwargs)
        else:
            run = Run(*args, idx=idx, **kwargs)
        self.runs.append(run)
        return run

    def add_run(self, run: Union[Run, RunInitializer], ignore_idx: bool = True):
        """TODO."""
        if ignore_idx:
            idx = len(self.runs)
        else:
            raise NotImplementedError
        if isinstance(run, RunInitializer):
            self.runs.append(run)
        elif isinstance(run, Run):
            raise NotImplementedError
        else:
            assert False
        logger.debug("Importing run with id %s", idx)

    #  def update_run(self): # TODO TODO
    #      pass

    def get_reports(self, results: Optional[RunResult] = None):
        """Returns a full report which includes all runs in this session."""
        if self.report:
            return self.report

        if results is None:
            logger.warning("Use of session.get_reports without args is deprecated. Please pass list of RunResults!")

            reports = [run.get_report(session=self) for run in self.runs if not isinstance(run, RunInitializer)]
        else:
            assert isinstance(results, list)
            if len(results) == 0:
                logger.warning("The session results are empty")
            # TODO: warn if None!
            reports = [res.get_report(session=self) for res in results if res is not None]

        merged = Report()
        merged.add(reports)
        if getattr(self, "parent", None):
            merged.pre_df["Session"] = self.idx
        return merged

    def enumerate_runs(self, initialize=True):
        """Update run indices."""
        if getattr(self, "recovering", False):
            for run in self.runs:
                if initialize and isinstance(run, Run):
                    run.init_directory(parent=self.runs_dir)
            self.next_run_idx = max(run.idx for run in self.runs) + 1
            return
        # Find start index
        max_idx = -1
        for run in self.runs:
            if not isinstance(run, RunInitializer) and run.archived:
                max_idx = max(max_idx, run.idx)
        run_idx = max_idx + 1
        last_run_idx = None
        for run in self.runs:
            if isinstance(run, RunInitializer):
                run.idx = run_idx
                run_idx += 1
                last_run_idx = run.idx
            elif not run.archived:
                run.idx = run_idx
                # run.init_directory(session=self)
                if initialize:
                    run.init_directory(parent=self.runs_dir)
                run_idx += 1
                last_run_idx = run.idx
        self.next_run_idx = run_idx
        if last_run_idx is not None:
            self.update_latest_run_symlink(last_run_idx)

    def update_latest_run_symlink(self, latest_run_idx):
        run_link = self.runs_dir / "latest"  # TODO: Create relative symlink using os.path.relpath for portability
        if os.path.islink(run_link):
            os.unlink(run_link)
        os.symlink(self.runs_dir / str(latest_run_idx), run_link)

    def request_run_idx(self):
        """Return next free run index."""
        ret = self.next_run_idx
        self.next_run_idx += 1
        # TODO: find a better approach for this
        return ret

    def process_runs(
        self,
        until=RunStage.DONE,
        per_stage=False,
        print_report=False,
        num_workers=1,
        num_workers_per_stage=None,
        progress=False,
        export=False,
        context=None,
        noop=False,
        monitor=None,
    ):
        """Process a runs in this session until a given stage."""

        # TODO: Add configurable callbacks for stage/run complete
        assert self.active, "Session needs to be opened first"

        assert len(self.runs) > 0, "List of runs is empty"
        self.enumerate_runs(initialize=False)
        # Keep the policy with the run, including initializers sent to workers.
        for run in self.runs:
            if self.cleanup and isinstance(run, (Run, RunInitializer)):
                if run.config is None:
                    run.config = {}
                run.config.setdefault("session.cleanup", True)
                run.config.setdefault("session.keep_failed", self.keep_failed)
        if not getattr(self, "recovering", False):
            self._save_manifest(until, "running")
        if not self.needs_initializer:
            self.runs = [run.realize(context=context) if isinstance(run, RunInitializer) else run for run in self.runs]
        self.enumerate_runs()
        if getattr(self, "recovering", False):
            self._save_manifest(until, "running")
        from .checkpoint import write

        for run in self.runs:
            if isinstance(run, Run):
                run.checkpoint_enabled = True
                if not (run.dir / "checkpoint.json").exists():
                    write(run, "ready")
        self.report = None
        assert num_workers > 0, "num_workers can not be < 1"
        remote_config = None
        if self.rpc_tracker:
            assert self.executor == "rpc"
            remote_config = RemoteConfig(self.rpc_tracker, self.rpc_key, self.rpc_artifacts)
        else:
            assert self.executor != "rpc"
        scheduler = SessionScheduler(
            self.runs,
            until,
            executor=self.executor,
            per_stage=per_stage,
            progress=progress,
            num_workers=num_workers,
            num_workers_per_stage=num_workers_per_stage,
            use_init_stage=self.use_init_stage,
            session=self,
            shuffle=self.shuffle,
            batch_size=self.batch_size,
            parallel_jobs=self.parallel_jobs,
            remote_config=remote_config,
            monitor=monitor,
        )
        if noop:
            logger.info(self.prefix + "Skipping processing of runs")
            if self.needs_initializer:
                scheduler.initialize(context=context)
            self._save_manifest(until, "stopped")
            return True

        self.runs, self.results = scheduler.process(export=export, context=context)
        if monitor:
            monitor.log.emit("phase", name="postprocessing")
        if not self._warned_unused_config:
            tracker = ConfigTracker()
            for result in self.results:
                if result and result.config_tracker:
                    tracker = tracker.merge(result.config_tracker)
            self._warned_unused_config = tracker.check()
        report = self.get_reports(results=self.results)
        scheduler.print_summary()
        report = scheduler.postprocess(report, dest=self.dir, context=context)
        if monitor:
            monitor.log.emit("phase", name="exporting")
        report_file = Path(self.dir) / f"report.{self.report_fmt}"
        report.export(report_file)
        results_dir = context.environment.paths["results"].path
        results_file = results_dir / f"{self.label}.{self.report_fmt}"
        report.export(results_file)
        logger.info(self.prefix + "Done processing runs")
        if self.cleanup_runs:
            # TODO: does this work with runinitializers?
            logger.info(self.prefix + "Cleaning up runs")
            count = 0
            for run in self.runs:
                if hasattr(run, "cleanup_directories"):
                    run.cleanup_directories()
                    count += 1
            logger.info(self.prefix + f"Done cleaning {count} runs")
        self.report = report
        if print_report:
            logger.info("Report:\n%s", str(report.df))

        success = (
            scheduler.num_failures == 0
            and not any(res is not None and res.failing for res in self.results)
            and not any(getattr(run, "_retry_pending", False) for run in self.runs)
        )
        self._save_manifest(until, "stopped" if success else "failed")
        return success

    def _save_manifest(self, until, status):
        """Atomically record the plan and invocation outcome, including unstarted runs."""
        runs = []
        for run in self.runs:
            initializer = run if isinstance(run, RunInitializer) else run.initializer()
            runs.append(initializer._serialize()["runs"][0])
        manifest = {
            "version": 1,
            "status": status,
            "until": getattr(until, "name", str(until)),
            "config": self.config,
            "runs": runs,
            "retry_pending": [run.idx for run in self.runs if getattr(run, "_retry_pending", False)],
        }

        if getattr(self, "parent", None):
            manifest["parent"] = self.parent

        # YAML initializers use string paths; checkpoint.json preserves typed state.
        def plain(value):
            if isinstance(value, Path):
                return str(value)
            if isinstance(value, dict):
                return {key: plain(item) for key, item in value.items()}
            if isinstance(value, (list, tuple, set)):
                return [plain(item) for item in value]
            return value

        temporary = self.dir / "session.yml.tmp"
        with temporary.open("w", encoding="utf-8") as handle:
            yaml.safe_dump(plain(manifest), handle)
        temporary.replace(self.dir / "session.yml")

    def discard(self):
        """Discard a run and remove its directory."""
        self.close()
        if self.dir.is_dir():
            logger.debug("Cleaning up discarded session")
            shutil.rmtree(self.dir)

    def __repr__(self):
        return f"Session(idx={self.idx},status={self.status},runs={self.runs})"

    @property
    def active(self):
        """Get active property."""
        return self.status == SessionStatus.OPEN

    @property
    def failing(self):
        """Get failng property."""

        # via report
        if self.report:
            df = self.report.df
            if "Failing" in df.columns:
                if df["Failing"].any():
                    return True
        # via runs
        if len(self.runs) > 0:
            for run in self.runs:
                if run.failing:
                    return True

        return False

    def open(self):
        """Open this session."""
        self.opened_at = datetime.now()
        if self.dir is None:
            assert not self.archived
            self.tempdir = tempfile.TemporaryDirectory()
            self.dir = Path(self.tempdir.name)
        else:
            if not self.dir.is_dir():
                self.dir.mkdir(parents=True)
        if self.session_lock is None:
            self.session_lock = filelock.FileLock(os.path.join(self.dir, ".lock"))
        try:
            if not self.session_lock.is_locked:
                self.session_lock.acquire(timeout=10)
        except filelock.Timeout as err:
            raise RuntimeError("Lock on session could not be acquired.") from err
        self.status = SessionStatus.OPEN
        (self.dir / "label.txt").write_text(self.label, encoding="utf-8")
        (self.dir / "timestamp.txt").write_text(self.timestamp, encoding="utf-8")
        if not os.path.exists(self.runs_dir):
            os.mkdir(self.runs_dir)

    def close(self, err=None):
        """Close this run."""
        # Workers have joined before the session closes. Keep the session lock
        # while discarding the shared cache, never a workspace/global cache.
        cache_dir = self.dir / "ccache"
        if self.ccache_cleanup and cache_dir.is_dir() and not cache_dir.is_symlink():
            shutil.rmtree(cache_dir)
        if err:
            self.status = SessionStatus.ERROR
        else:
            self.status = SessionStatus.CLOSED
        self.closed_at = datetime.now()
        self.session_lock.release()
        if os.path.exists(self.session_lock.lock_file):
            os.remove(self.session_lock.lock_file)
        if self.tempdir:
            self.tempdir.cleanup()
