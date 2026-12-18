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
"""Definition if the contextmanager for mlonmcu environments."""

import sys
import os
import shutil
import tempfile
from typing import List, Union, Optional, Dict
from pathlib import Path
import filelock
import yaml

from mlonmcu.utils import ask_user
from mlonmcu.logging import get_logger, set_log_file
from mlonmcu.session.run import ArchivedRun, RunInitializer
from mlonmcu.session.session import Session
from mlonmcu.setup.cache import TaskCache
import mlonmcu.setup.utils as utils
from mlonmcu.plugins import process_extensions
from mlonmcu.context.read_write_filelock import ReadFileLock, WriteFileLock, RWLockTimeout

from mlonmcu.environment.environment import Environment, UserEnvironment

from mlonmcu.environment.list import get_environments_map
from mlonmcu.environment.config import get_environments_dir, get_plugins_dir
from mlonmcu.environment.python_utils import get_workspace_process_env

logger = get_logger()


EXPORT_ARCHIVES = {".tar.gz": "gztar", ".tar.xz": "xztar", ".tar": "tar", ".zip": "zip"}
_CHECKPOINT_FILES = {
    "checkpoint.json",
    "checkpoint.json.tmp",
    "checkpoint_required",
    "checkpoint_artifacts",
    "stage_checkpoints",
    "inherited_artifacts",
}


def lookup_environment() -> Environment:
    """Helper function to automatically find a suitable environment.

    This function is used if neither a name nor a path of the environment was specified by the user.
    The lookup follows a predefined order:
    - Check current working directory
    - Check MLONMCU_HOME environment variable
    - Default environment for current user

    Returns
    -------
    environment : Path
        The environment (if the lookup was successful).
    """
    logger.debug("Starting lookup for mlonmcu environment")

    logger.debug("First checking in local working directory")
    path = os.path.join(os.getcwd(), "environment.yml")
    if os.path.exists(path):
        logger.debug("Found environment directory: %s", path)
        return path

    logger.debug("Next checking environment variables")
    home = os.environ.get("MLONMCU_HOME")
    if home:
        path = os.path.join(home, "environment.yml")
        if os.path.exists(path):
            logger.debug("Found environment directory: %s", path)
            return path

    logger.debug("Looking for default environment for current user")
    envs_list = get_environments_map()
    if "default" in envs_list:
        assert "path" in envs_list["default"]
        directory = envs_list["default"]["path"]
        path = os.path.join(directory, "environment.yml")
        if os.path.exists(path):
            logger.debug("Found environment directory: %s", path)
            return path
    return None


def get_environment_by_path(path: Union[str, Path]) -> Environment:
    """Utility to find an environment file using a supplied path.

    Parameters
    ----------
    path : str/Path
        The path of the environment (or its YAML file).

    Returns
    -------
    Environment:
        The environment (if the lookup was successful).
    """
    if isinstance(path, str):
        path = Path(path)
    assert isinstance(path, Path)
    if path.is_dir():
        path = path / "environment.yml"
    if path.is_file():
        return path
    return None


def get_environment_by_name(name: str) -> Environment:
    """Utility to find an environment file using a supplied name.

    Parameters
    ----------
    name : str
        The name/alias if the environment.

    Returns
    -------
    Environment :
        The environment (if the lookup was successful).
    """
    # TODO: parse the ini file instead
    environments_dir = get_environments_dir()
    if environments_dir.is_dir():
        path = environments_dir / name
        if path.is_dir():
            return get_environment_by_path(path)
    return None


def get_ids(directory: Path) -> List[int]:
    """Get a sorted list of ids for sessions/runs found in the given directory.

    Parameters
    ----------
    directory : Path
        Directory where the sessions/runs are stored.

    Returns:
    list
        List of integers representing the session numbers. Empty list if directory does not exist.
    """
    if not directory.is_dir():
        return []

    ids = [int(o) for o in os.listdir(directory) if os.path.isdir(directory / o) and not os.path.islink(directory / o)]
    return sorted(ids)  # TODO: sort by session datetime?


def lookup_session_label(session_labels: Dict[str, int], sess_idx: int) -> Optional[int]:
    for label, session in session_labels.items():
        if session == sess_idx:
            return label
    return None


def get_session_labels(env: Environment) -> Dict[str, int]:
    # TODO: write session label to sess dir instead!
    ret = {}
    results_dir = env.paths["results"].path
    # TODO: handle excel reports was well?
    csv_files = list(results_dir.glob("*.csv"))
    max_csv_files = 50
    if len(csv_files) > max_csv_files:
        logger.warning(
            "Too many (%d) CSV files in results directory. Reading only %d reports...", len(csv_files), max_csv_files
        )
        csv_files = list(sorted(csv_files))[-max_csv_files:]
    for csv_file in csv_files:
        label = csv_file.stem
        import pandas as pd

        try:
            report_df = pd.read_csv(csv_file)
        except pd.errors.EmptyDataError:
            continue
        # not all reports will have session col
        if "Session" not in report_df.columns:
            continue
        if len(report_df) == 0:
            continue
        sessions = list(report_df["Session"].unique())
        assert len(sessions) == 1
        session = sessions[0]
        ret[label] = session
    return ret


def load_recent_sessions(env: Environment, count: int = None) -> List[Session]:
    """Get a list of recent sessions for the environment.

    Parameters
    ----------
    env : Environment
        MLonMCU environment which should be used.
    count : int
        Maximum number of sessions to return. Collect all if None.

    Returns
    -------
    list:
        The resulting list of session objects.
    """

    if count is not None:
        raise NotImplementedError()
    sessions = []

    sessions_directory = env.paths["temp"].path / "sessions"

    # TODO: in the future also strs (custom or hash) should be allowed
    session_ids = get_ids(sessions_directory)

    session_labels = get_session_labels(env)

    for sid in session_ids:
        session_directory = sessions_directory / str(sid)
        destination_file = session_directory / "destination.txt"
        if destination_file.is_file():
            session_directory = Path(destination_file.read_text().strip())
        # session_file = sessions_directory / str(sid) / "session.txt"
        # if not session_file.is_file():
        #     continue
        runs_directory = session_directory / "runs"
        run_ids = get_ids(runs_directory)
        runs = []
        for rid in run_ids:
            run_directory = runs_directory / str(rid)
            # run_file = run_directory / "run.txt"
            # run = Run.from_file(run_file)  # TODO: actually implement run restore
            run = ArchivedRun.from_dir(run_directory)
            # run.archived = True
            # run.dir = run_directory
            run.idx = rid
            run.dir = run_directory
            runs.append(run)
        label_file = session_directory / "label.txt"
        label = label_file.read_text() if label_file.is_file() else lookup_session_label(session_labels, sid)
        if label is None:
            label = "unknown"
        session = Session(idx=sid, label=label, archived=True, dest=session_directory)
        session.runs = runs
        session.dir = session_directory
        sessions.append(session)
    return sessions


def resolve_environment_file(name: str = None, path: str = None) -> Path:
    """Utility to find the environment file by a optionally given name or path.

    The lookup is performed in a predefined order:
    - If specified: name/path
    - Else: see lookup_environment()

    Parameters
    ----------
    name : str
        Hint for the environment name provided by the user.
    path : str
        Hint for the environment path provided by the user.

    Returns
    -------
    Path :
        Path to the found environment.yml (if sucessful)
    """
    if name and path:
        raise RuntimeError("mlonmcu environments are specified either by name OR path")
    if name:
        env_file = get_environment_by_name(name)
    elif path:
        env_file = get_environment_by_path(path)
    else:
        env_file = lookup_environment()
        if not env_file:
            raise RuntimeError("Lookup for mlonmcu environment was not successful.")
    assert env_file is not None, "Environment not found!"
    return Path(env_file)


def setup_logging(environment):
    """Check logging settings for environment and initialize the logs directory.

    Attributes
    ----------
    environment : Environment
        The MLonMCU Environment where paths, repos, features,... are configured.
    """
    defaults = environment.defaults
    level = defaults.log_level
    to_file = defaults.log_to_file
    rotate = defaults.log_rotate
    if to_file:
        assert "logs" in environment.paths, "To use a logfile, define a logging directory in your environment.yml"
        directory = environment.paths["logs"].path
        if not directory.is_dir():
            directory.mkdir()
        path = directory / "mlonmcu.log"
        set_log_file(path, level=level, rotate=rotate)


class MlonMcuContext:
    """Contextmanager for mlonmcu environments.

    Attributes
    ----------
    environment : Environment
        The MLonMCU Environment where paths, repos, features,... are configured.
    deps_lock : str ("read" or "write" default "write")
        Read means that the program does not write to the ./deps folder in the env folder.
    sessions : list
        List of sessions for the current environment.
    session_idx : list
        A counter for determining the next session index.
    cache : TaskCache
        The cache where paths of installed dependencies can be looked up.


    """

    def __init__(self, name: str = None, path: str = None, deps_lock: str = "write", preserve_sessions=False):
        env_file = resolve_environment_file(name=name, path=path)
        assert env_file is not None, "Unable to find a MLonMCU environment"
        self.environment = UserEnvironment.from_file(env_file)  # TODO: move to __enter__
        actual_home = env_file.parent.resolve()
        specified_home = Path(self.environment.home).resolve()
        if specified_home != actual_home:
            logger.warning(
                "The HOME directory %s specified in environment.yml does not match workspace directory %s!",
                specified_home,
                actual_home,
            )
        setup_logging(self.environment)
        assert deps_lock in ["read", "write"]
        if deps_lock == "read":
            self.deps_lock = ReadFileLock(os.path.join(self.environment.home, ".deps_lock"))
        elif deps_lock == "write":
            self.deps_lock = WriteFileLock(os.path.join(self.environment.home, ".deps_lock"))
        self.latest_session_link_lock = filelock.FileLock(
            os.path.join(self.environment.home, ".latest_session_link_lock")
        )
        # Reusing lock for latest session link here...
        try:
            lock = self.latest_session_link_lock.acquire(timeout=10)
        except filelock.Timeout as err:
            raise RuntimeError("Lock on current context could not be aquired.") from err
        else:
            with lock:
                self.sessions = load_recent_sessions(self.environment)
                if self.environment.defaults.cleanup_auto and not preserve_sessions:
                    logger.debug("Cleaning up old sessions automaticaly")
                    self.cleanup_sessions(keep=self.environment.defaults.cleanup_keep, interactive=False)
                    self.sessions = load_recent_sessions(self.environment)
                self.session_idx = self.sessions[-1].idx if len(self.sessions) > 0 else -1
                logger.debug(f"Restored {len(self.sessions)} recent sessions")
        self.cache = TaskCache()
        self.export_paths = set()
        self._previous_process_env = None
        self._active_session = None

    def create_session(self, label="", config=None, dest: Optional[Union[str, Path]] = None):
        try:
            lock = self.latest_session_link_lock.acquire(timeout=10)
        except filelock.Timeout as err:
            raise RuntimeError("Lock on current context could not be aquired.") from err
        else:
            with lock:
                """Create a new session in the current context."""
                active = {session.idx: session for session in self.sessions if session.active}
                self.sessions = [active.get(session.idx, session) for session in load_recent_sessions(self.environment)]
                idx = max((session.idx for session in self.sessions), default=-1) + 1
                logger.debug("Creating a new session with idx %s", idx)
                temp_directory = self.environment.paths["temp"].path
                sessions_directory = temp_directory / "sessions"
                sessions_directory.mkdir(exist_ok=True, parents=True)
                session_dir = sessions_directory / str(idx)
                session = Session(idx=idx, label=label, dest=dest if dest is not None else session_dir, config=config)
                session_dir.mkdir(parents=True, exist_ok=False)
                if dest is not None and Path(dest).resolve() != session_dir.resolve():
                    (session_dir / "destination.txt").write_text(str(Path(dest).resolve()))
                self.sessions.append(session)
                self._active_session = session
                self.session_idx = idx
                # TODO: move this to a helper function
                session_link = sessions_directory / "latest"
                if os.path.islink(session_link):
                    os.unlink(session_link)
                os.symlink(session.dir.resolve(), session_link)
        return session

    def load_cache(self):
        """If available load the cache.ini file in the deps directory"""
        if self.environment:
            if self.environment.paths:
                if "deps" in self.environment.paths:
                    deps_dir = self.environment.paths["deps"].path
                    if deps_dir.is_dir():
                        cache_file = deps_dir / "cache.ini"
                        if cache_file.is_file():
                            logger.info("Loading environment cache from file")
                            self.cache.read_from_file(cache_file)
                            logger.info("Successfully initialized cache")
                            return
        logger.info("No cache found in deps directory")

    def load_extensions(self, skip_loaded=False):
        """If available load the extensions.py scripts in the plugin directories"""
        if self.environment:
            allow_extensions = self.environment.vars.get("allow_extensions", False)
            if not allow_extensions:
                return

        # TODO: check vars.enable_extensions before!
        def _load(plugins_dir, hint="Unknown"):
            if plugins_dir.is_dir():
                extensions_file = plugins_dir / "extensions.py"
                if extensions_file.is_file():
                    logger.info(f"Loading extensions.py ({hint})")
                    process_extensions(extensions_file, desc=hint.lower(), skip_loaded=skip_loaded)

        # global (user)
        plugins_dir = Path(get_plugins_dir())
        _load(plugins_dir, hint="User")

        # local (environment)
        if self.environment:
            if self.environment.paths:
                if "plugins" in self.environment.paths:
                    plugins_dir = self.environment.paths["plugins"].path
                    _load(plugins_dir, hint="Environment")

    @property
    def current_session(self):
        """The selected session, which need not be the most recent session."""
        return self._active_session or (self.sessions[-1] if self.sessions else None)

    def find_session(self, selector=None):
        """Select latest, an ID, or an exact unique label without changing session order."""
        if not self.sessions:
            raise RuntimeError("There is no recent session available")
        if selector is None or selector is True or selector == "latest":
            return self.sessions[-1]
        text = str(selector)
        if text.startswith("id:"):
            try:
                index = int(text[3:])
            except ValueError as err:
                raise ValueError(f"Invalid session ID: {text[3:]}") from err
            matches = [session for session in self.sessions if session.idx == index]
        elif text.startswith("label:"):
            matches = [session for session in self.sessions if session.label == text[6:]]
        elif text.isdecimal() or isinstance(selector, int):
            matches = [session for session in self.sessions if session.idx == int(selector)]
        else:
            matches = [session for session in self.sessions if session.label == text]
        if not matches:
            raise RuntimeError(f"No session matches {selector!r}")
        if len(matches) > 1:
            ids = ", ".join(str(session.idx) for session in matches)
            raise RuntimeError(f"Session label {selector!r} is ambiguous (IDs: {ids}); select an ID")
        return matches[0]

    def get_session(
        self, label="", resume=False, config=None, dest=None, retry=False, session=None, fork=False, fork_until=None
    ) -> Session:
        """Get an active session if available, else create a new one.

        Returns
        -------
        Session:
            An active session
        """
        forking = fork is not False and fork is not None
        if sum((bool(resume), bool(retry), forking)) > 1:
            raise ValueError("--resume, --retry and --fork are mutually exclusive")
        if fork_until is not None and not forking:
            raise ValueError("--fork-until requires --fork")
        if forking:
            from mlonmcu.session.fork import fork_session

            if session is not None and fork is not True:
                raise ValueError("Specify a session either after the mode flag or with --session, not both")
            return fork_session(
                self, session if session is not None else fork, label=label, config=config, dest=dest, until=fork_until
            )
        if resume or retry:
            from mlonmcu.session.checkpoint import read

            if not self.sessions:
                raise RuntimeError("There is no recent session available")
            mode_selector = resume if resume else retry
            if session is not None and mode_selector is not True:
                raise ValueError("Specify a session either after the mode flag or with --session, not both")
            source = self.find_session(session if session is not None else mode_selector)
            if dest is not None and Path(dest).resolve() != source.dir.resolve():
                raise ValueError("Recovery must use the original session directory")
            overrides = config or {}
            if any(
                not key.startswith("session.") and key not in ("runs_per_stage", "print_report") for key in overrides
            ):
                raise ValueError("Recovery only supports scheduling/session configuration overrides")
            source_lock = filelock.FileLock(str(source.dir / ".lock"))
            try:
                source_lock.acquire(timeout=0)
            except filelock.Timeout as err:
                raise RuntimeError("Cannot recover a session while it is running") from err
            try:
                if (source.dir / "fork_incomplete").exists():
                    raise RuntimeError("Cannot recover an incomplete fork; fork its original parent again")
                manifest = source.dir / "session.yml"
                if not manifest.is_file():
                    raise RuntimeError("Cannot restore stages: this session has no persistent checkpoint manifest")
                with manifest.open(encoding="utf-8") as handle:
                    saved = yaml.safe_load(handle)
                if saved.get("version") != 1:
                    raise RuntimeError("Cannot restore stages: unsupported session checkpoint version")
                runs = RunInitializer.from_file(manifest)
                saved_config = {f"session.{key}": value for key, value in saved["config"].items()}
                session = Session(
                    idx=source.idx,
                    label=label or (source.dir / "label.txt").read_text(),
                    dest=source.dir,
                    config={**saved_config, **overrides},
                )
                if session.executor not in ("thread_pool", "process_pool"):
                    raise ValueError("Persistent recovery currently supports thread_pool and process_pool executors")
                selected = 0
                for run in runs:
                    path = source.dir / "runs" / str(run.idx) / "checkpoint.json"
                    state = read(path) if path.is_file() else None
                    if state is None and (
                        saved["status"] == "stopped" or (path.parent / "checkpoint_required").exists()
                    ):
                        raise RuntimeError(f"Cannot restore stages: missing checkpoint {path}")
                    affected = (
                        state is None
                        or state["status"] in ("failed", "running")
                        or run.idx in saved.get("retry_pending", [])
                    )
                    if state and state["status"] == "ready" and saved["status"] != "stopped":
                        affected = True
                    if state and saved["status"] == "running":
                        required = {stage.name for stage in run.pipeline.through(saved["until"])}
                        post = run.pipeline.postprocess_stage
                        if post is not None:
                            required.add(post.name)
                        unfinished = required.intersection(state["active_stages"]) - set(state["completed"])
                        affected = affected or bool(unfinished)
                    eligible = affected if retry else not affected
                    if state is None and not retry:
                        raise RuntimeError("Session has unstarted/interrupted runs; use --retry")
                    run.checkpoint = str(path) if state else None
                    run.skip_processing = not eligible
                    run._retry_pending = affected and not eligible
                    selected += int(eligible)
                    session.add_run(run)
                if not selected:
                    raise RuntimeError(
                        "No eligible runs: use --retry for failures/interruptions or --resume for stopped runs"
                    )
                timestamp = source.dir / "timestamp.txt"
                if timestamp.is_file():
                    session.timestamp = timestamp.read_text()
                session.parent = saved.get("parent")
                session.recovering = True
                session.session_lock = source_lock
                session.open()
                position = next(i for i, existing in enumerate(self.sessions) if existing.idx == source.idx)
                self.sessions[position] = session
                self._active_session = session
                return session
            except BaseException:
                source_lock.release()
                Path(source_lock.lock_file).unlink(missing_ok=True)
                raise

        if session is not None:
            raise ValueError("--session requires --resume, --retry, --rerun or --fork")
        if self.current_session is None or not self.current_session.active:
            return self.create_session(label=label, config=config, dest=dest)
        return self.current_session

    def __enter__(self):
        logger.debug("Enter MlonMcuContext")
        if self.deps_lock.is_locked:
            raise RuntimeError(
                "Lock on current context could not be acquired. "
                f"Current context is locked via: {self.deps_lock.filepath}"
            )
        if self.deps_lock:
            logger.debug("Locking context")
            try:
                self.deps_lock.acquire()
            except RWLockTimeout as err:
                raise RuntimeError(
                    "Lock on current context could not be aquired. "
                    f"Current context is locked via: {self.deps_lock.filepath}"
                ) from err
        if self.environment.python.venv:
            paths_file = self.environment.lookup_path("deps").path / "paths.sh"
            self._previous_process_env = {key: os.environ.get(key) for key in ("PATH", "VIRTUAL_ENV")}
            os.environ.update(get_workspace_process_env(self.environment.python.venv, paths_file=paths_file))
        self.load_cache()
        self.load_extensions()
        return self

    def cleanup(self):
        """Clean up the context before leaving the context by closing all active sessions"""
        logger.debug("Cleaning up active sessions")
        for session in self.sessions:
            if session.active:
                session.close()

    @property
    def is_clean(self):
        """Return true if all sessions in the context are inactive"""
        return not any(sess.active for sess in self.sessions)

    # WARNING: this will remove the actual session directories!
    def cleanup_sessions(self, keep=10, interactive=True):
        """Utility to cleanup old sessions from the disk."""
        assert self.is_clean
        all_sessions = self.sessions
        to_keep = all_sessions[-keep:] if keep > 0 else []
        to_remove = self.sessions[:-keep] if keep > 0 else self.sessions
        count = len(to_remove)
        if count > 0:
            temp_dir = self.environment.lookup_path("temp").path
            sessions_dir = temp_dir / "sessions"
            if interactive:
                print(
                    f"The following {count} sessions will be removed from the environments temp directory ({temp_dir}):"
                )
                print(" ".join([str(session.idx) for session in to_remove]))

            if ask_user("Are your sure?", default=not interactive, interactive=interactive):
                for session in to_remove:
                    session_dir = sessions_dir / str(session.idx)
                    if not session_dir.is_dir():
                        # Skip / Dir does not exist
                        continue
                    session_lock = session.dir / ".lock"
                    if session_lock.is_file():
                        # Skip / Session locked (unclean or in progress)
                        continue
                    shutil.rmtree(session_dir)
                self.sessions = to_keep
                self.session_idx = self.sessions[-1].idx if len(self.sessions) > 0 else -1
                if interactive:
                    print("Done")
            else:
                if interactive:
                    print("Aborted")
        else:
            if interactive:
                print("No sessions selected for removal")
        # We currently do not support rewirting the indices to start from scratch again as this
        # would lead to inconsitencies with the path in the report/cmake build dirtectory

    def get_sessions_runs_idx(self):
        sessions_dict = {}
        for session in self.sessions:
            session_runs_idx = [run.idx if run.idx is not None else i for i, run in enumerate(session.runs)]
            sessions_dict[session.idx] = session_runs_idx
        return sessions_dict

    def print_summary(self, sessions=True, runs=False, labels=True):
        def print_sessions(sessions_runs, with_runs=False, with_labels=True):
            print("Sessions:")
            session_index_map = {session.idx: i for i, session in enumerate(self.sessions)}
            for session, runs in sessions_runs.items():
                print(f"  - {session}", end="")
                if with_runs:
                    print(" (" + self.sessions[session_index_map[session]].label + ")", end="")
                if with_runs:
                    print(" [runs: " + " ".join([str(run) for run in runs]) + "]", end="")
                print()

        print("Context Summary\n")
        sessions_runs = self.get_sessions_runs_idx()
        print_sessions(sessions_runs, with_runs=runs, with_labels=labels)

    def lookup(self, key, flags=None):
        user_vars = self.environment.vars
        if key in user_vars:
            return user_vars[key]
        return self.cache[key, flags]

    def export(
        self, dest, session_ids=None, run_ids=None, session_labels=None, interactive=True, *, exclude_checkpoints=False
    ):
        dest = Path(dest)
        if (dest.is_file() and dest.exists()) or (dest.is_dir() and utils.is_populated(dest)):
            if not ask_user("Destination is already populated! Overwrite?", default=True, interactive=interactive):
                print("Aborted")
                return
        ext = next((suffix for suffix in EXPORT_ARCHIVES if dest.name.endswith(suffix)), None)
        if session_labels is None:
            session_labels = []
        if session_ids is None:
            session_ids = []
        if len(session_ids) == 0 and len(session_labels) == 0:
            # Can not select all sessions, fall back to latest session
            session_ids = [-1]

        if run_ids is not None:
            assert len(session_ids) + len(session_labels) == 1, "Can only choose runs of a single session"

        def find_session(session_id: Optional[int] = None, session_label: Optional[str] = None):
            assert (session_id is None) ^ (session_label is None)
            if len(self.sessions) == 0:
                return None

            if session_id is not None:
                if session_id == -1:
                    assert len(self.sessions) > 0
                    return self.sessions[-1]

                for session in self.sessions:
                    if session.idx == session_id:
                        return session

            if session_label is not None:
                ret = []
                for session in reversed(self.sessions):
                    if session.label == session_label:
                        ret.append(session)
                if len(ret) == 0:
                    return None
                if len(ret) > 1:
                    logger.warning("Found multiple matches for label %s. Picking most recent session!", session_label)
                ret = ret[0]
                return ret

            return None

        with tempfile.TemporaryDirectory() as tmpdirname:
            tmpdir = Path(tmpdirname)
            # Preserve hard links inside the staging tree, including when it
            # lives on a different filesystem from the original run.
            staged_links = {}

            def copy_artifact(src, dst):
                stat = os.stat(src)
                if stat.st_nlink > 1:
                    inode = (stat.st_dev, stat.st_ino)
                    if inode in staged_links:
                        os.link(staged_links[inode], dst)
                        return dst
                    staged_links[inode] = dst
                return shutil.copy2(src, dst)

            def copy_runs(src, dst, whole_session):
                def ignore(directory, names):
                    path = Path(directory)
                    run_root = path.parent == src and path.name.isdecimal() if whole_session else path == src
                    return _CHECKPOINT_FILES.intersection(names) if run_root else set()

                shutil.copytree(
                    src,
                    dst,
                    dirs_exist_ok=True,
                    symlinks=whole_session,
                    copy_function=copy_artifact,
                    ignore=ignore if exclude_checkpoints else None,
                )

            sessions = []
            for label in session_labels:
                session = find_session(session_label=label)
                if session is None:
                    print(
                        f"Lookup for session label {label} failed. Available:",
                        " ".join(set([str(s.label) for s in self.sessions])),
                    )
                    sys.exit(1)
                sessions.append(session)
            for sid in session_ids:
                session = find_session(session_id=sid)
                if session is None:
                    print(
                        f"Lookup for session id {sid} failed. Available:", " ".join([str(s.idx) for s in self.sessions])
                    )
                    sys.exit(1)
                sessions.append(session)
            for session in dict.fromkeys(sessions):
                if len(sessions) == 1:
                    base = tmpdir
                else:
                    base = tmpdir / str(session.idx)
                if run_ids is None:
                    src = session.dir / "runs"
                    report_path = session.dir / "report.csv"  # TODO: only works for csv
                    # TODO: use artifacts from restored session instead
                    copy_runs(src, base, whole_session=True)
                    # Keep the exported latest alias inside the exported session.
                    latest = base / "latest"
                    if latest.is_symlink():
                        target = (src / "latest").resolve()
                        if target.parent == src.resolve():
                            latest.unlink()
                            latest.symlink_to(target.name)
                    if report_path.is_file():
                        shutil.copyfile(report_path, base / "report.csv")
                else:
                    base = base / "runs"
                    for rid in dict.fromkeys(run_ids):
                        if rid >= len(session.runs):
                            print(
                                f"Lookup for run id {rid} failed in session {session.idx}. Available:",
                                " ".join([str(i) for i in range(len(session.runs))]),
                            )
                            sys.exit(1)
                        run = session.runs[rid]  # TODO: We currently do not check if the index actually exists
                        assert run is not None
                        if len(run_ids) == 1 and len(sessions) == 1:
                            run_base = tmpdir
                        else:
                            run_base = base / str(rid)
                        src = run.dir
                        copy_runs(src, run_base, whole_session=False)
            if ext:
                print(f"Creating archive: {dest}")
                shutil.make_archive(str(dest).removesuffix(ext), EXPORT_ARCHIVES[ext], tmpdirname)
            else:
                print(f"Creating directory: {dest}")
                if dest.is_dir():
                    shutil.rmtree(dest)  # Cleanup old contents
                # dest.mkdir(exist_ok=True)
                shutil.move(tmpdirname, str(dest))
        print("Done")

    def __exit__(self, exception_type, exception_value, traceback):
        logger.debug("Exit MlonMcuContext")
        self.cleanup()
        if self._previous_process_env is not None:
            for key, value in self._previous_process_env.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value
            self._previous_process_env = None
        if self.deps_lock:
            logger.debug("Releasing lock on context")
            self.deps_lock.release()
        return False

    def get_read_only_context(self):
        return MlonMcuContextMinimal(self)


class MlonMcuContextMinimal:

    def __init__(self, context: MlonMcuContext):
        self.environment = context.environment
        self.cache = context.cache
