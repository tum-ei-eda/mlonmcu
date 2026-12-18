# SPDX-License-Identifier: Apache-2.0
"""Record and follow a session without opening a second workspace context."""

import argparse
from contextlib import contextmanager
import logging
import math
from pathlib import Path
import socket
import threading
import time

import psutil

from .dashboard import dashboard
from ..session.monitor import Host, SessionMonitor, SessionState, start_session

logger = logging.getLogger("mlonmcu")


def interval(value):
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError("expected a positive, finite interval in seconds")
    return value


def directory(value):
    if not Path(value).is_dir():
        raise argparse.ArgumentTypeError(f"not a directory: {value}")
    return value


def add_monitor_options(parser):
    parser.add_argument(
        "--monitor",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Record and display session, stage and host progress",
    )
    parser.add_argument(
        "--monitor-disk",
        type=directory,
        metavar="DIR",
        action="append",
        default=[],
        help="Monitor this filesystem (repeatable, enables --monitor)",
    )
    parser.add_argument(
        "--monitor-interval",
        type=interval,
        metavar="SECONDS",
        default=2.0,
        help="Seconds between resource samples and dashboard updates (default 2)",
    )


@contextmanager
def monitor_session(args, session, until):
    disks = getattr(args, "monitor_disk", [])
    enabled = getattr(args, "monitor", None)
    if enabled is False or (enabled is None and not disks):
        yield None
        return

    try:
        host = Host(disks)
        log = start_session(session, until, args.parallel)
    except OSError as exc:
        logger.warning("Cannot initialize the session monitor: %s", exc)
        yield None
        return
    logger.info("Session monitor log: %s", log.path)
    stop = threading.Event()
    state = SessionState()
    with log.path.open("rb") as stream, dashboard(redirect=session.executor == "thread_pool") as show:

        def refresh(final=False):
            try:
                log.emit("resources", **host.sample())
            except (OSError, psutil.Error):
                logger.warning("Cannot sample host resources", exc_info=True)
            if final:
                log.emit("end", status=monitor.status)
            try:
                state.read(stream)
                if state.session:
                    show(state)
            except Exception:
                logger.warning("Cannot refresh session monitor", exc_info=True)
                stop.set()

        def sample():
            while not stop.wait(args.monitor_interval):
                refresh()

        worker = threading.Thread(target=sample, name="mlonmcu-monitor", daemon=True)
        monitor = SessionMonitor(log, worker)
        refresh()
        if session.executor == "thread_pool":
            monitor.start_sampling()
        try:
            yield monitor
        except BaseException as exc:
            monitor.status = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
            raise
        finally:
            stop.set()
            if worker.ident is not None:
                worker.join()
            for run in session.runs:
                if getattr(run, "_monitor", None) is log:
                    del run._monitor
            refresh(final=True)


def monitor_path(args):
    if args.file:
        return args.file
    from ..context.context import resolve_environment_file
    from ..environment.environment import UserEnvironment

    env = UserEnvironment.from_file(resolve_environment_file(path=args.home))
    root = env.paths["temp"].path / "sessions"
    path = root / ("latest" if args.session is None else str(args.session))
    destination = path / "destination.txt"
    if destination.is_file():
        path = Path(destination.read_text().strip())
    return path / "monitor.jsonl"


def follow(path, once=False, delay=1.0):
    state = SessionState()
    with path.open("rb") as stream, dashboard() as show:
        while True:
            state.read(stream)
            if not state.session:
                raise ValueError(f"No session header in {path}")
            if not state.finished and state.session["host"] == socket.gethostname():
                if not psutil.pid_exists(state.session["pid"]):
                    # Re-read after the liveness check to catch a normal exit racing the reader.
                    state.read(stream)
                    if not state.finished:
                        state.update(dict(event="end", status="interrupted", time=state.updated))
            show(state)
            if once or state.finished:
                return state.phase
            time.sleep(delay)


def handle(args):
    try:
        path = monitor_path(args)
        if not path.is_file():
            raise ValueError(f"No monitor log at {path}. Start the flow with --monitor.")
        status = follow(path, args.once, args.interval)
    except KeyboardInterrupt:
        raise SystemExit(130)
    except (OSError, ValueError, RuntimeError) as exc:
        logger.error("%s", exc)
        raise SystemExit(1)
    if status in ("interrupted", "failed"):
        raise SystemExit(1)


def get_parser(subparsers):
    from .common import add_common_options, add_context_options

    parser = subparsers.add_parser("monitor", help="Follow a monitored session without acquiring a workspace lock")
    parser.set_defaults(func=handle)
    add_common_options(parser)
    add_context_options(parser)
    selector = parser.add_mutually_exclusive_group()
    selector.add_argument("--session", type=int, help="Session ID")
    selector.add_argument("--latest", action="store_true", help="Follow the latest session (default)")
    selector.add_argument("--file", type=Path, help="Read a monitor.jsonl directly")
    parser.add_argument("--once", action="store_true", help="Show the latest snapshot and exit")
    parser.add_argument("--interval", type=interval, default=1.0, help="Seconds between viewer refreshes")
