# Copyright (c) 2026 TUM Department of Electrical and Computer Engineering.
# SPDX-License-Identifier: Apache-2.0
"""Record effective flow commands and repeat them without checkpoint reuse."""

import argparse
import copy
import os
from pathlib import Path

import yaml

from .common import flow_context, handle_logging_flags

CONTROL_OPTIONS = {"resume", "retry", "rerun", "fork", "fork_until", "session"}
DISPATCH_OPTIONS = {"func", "flow_func", "subcommand", "subcommand2"}


def explicit_options(parser, argv, namespace):
    """Find explicitly supplied option destinations, including aliases and -cVALUE."""
    options = {}

    def collect(current):
        options.update(current._option_string_actions)
        for action in current._actions:
            if isinstance(action, argparse._SubParsersAction):
                selected = getattr(namespace, action.dest, None)
                if selected in action.choices:
                    collect(action.choices[selected])

    collect(parser)
    specified = set()
    for token in argv:
        if token == "--":
            break
        option = token.split("=", 1)[0]
        if option in options:
            specified.add(options[option].dest)
        elif token.startswith("--"):
            matches = {action.dest for name, action in options.items() if name.startswith(option)}
            if len(matches) == 1:
                specified.update(matches)
        elif token.startswith("-") and len(token) > 2:
            for char in token[1:]:
                action = options.get("-" + char)
                if action is None:
                    break
                specified.add(action.dest)
                if action.nargs != 0:
                    break
    return specified


def source_selector(args, mode):
    selector = getattr(args, mode)
    explicit = getattr(args, "session", None)
    if explicit is not None and selector is not True:
        raise ValueError("Specify a session either after the mode flag or with --session, not both")
    return explicit if explicit is not None else selector


def read_command(session):
    path = session.dir / "command.yml"
    if not path.is_file():
        return None
    with path.open(encoding="utf-8") as handle:
        command = yaml.safe_load(handle)
    if not isinstance(command, dict) or command.get("version") != 1 or not isinstance(command.get("options"), dict):
        raise RuntimeError(f"Unsupported or invalid recorded command: {path}")
    return command


def public_options(args):
    return {
        key: copy.deepcopy(value)
        for key, value in vars(args).items()
        if not key.startswith("_") and key not in DISPATCH_OPTIONS and not callable(value)
    }


def merge_options(base, args):
    """Replace explicit selections, but merge -c assignments with last value winning."""
    merged = copy.deepcopy(base)
    explicit = getattr(args, "_explicit", set()) - CONTROL_OPTIONS - DISPATCH_OPTIONS
    for name in explicit:
        if not hasattr(args, name):
            continue
        value = copy.deepcopy(getattr(args, name))
        if name == "config":
            merged[name] = (merged.get(name) or []) + (value or [])
        else:
            merged[name] = value
    if "quiet" in explicit and args.quiet:
        merged["verbose"] = False
    if "verbose" in explicit and args.verbose:
        merged["quiet"] = False
    if getattr(args, "models", None):
        merged["models"] = list(args.models)
        merged["initializer"] = None
    if "initializer" in explicit:
        merged["models"] = []
    for name in CONTROL_OPTIONS:
        merged[name] = None if name in ("session", "fork_until") else False
    return merged


def record_command(args, context, session):
    """Save before model/component initialization, so failed attempts can be repeated."""
    if not hasattr(args, "_parser"):
        return
    recovering = args.resume or getattr(args, "retry", False) or getattr(args, "fork", False)
    previous = read_command(session) if recovering else None
    if recovering and previous is None:
        # A run plan cannot reconstruct the original arguments, sweeps and cwd.
        return
    if previous:
        options = merge_options(previous["options"], args)
        for name in (
            "parallel",
            "parallel_per_stage",
            "progress",
            "monitor",
            "monitor_disk",
            "monitor_interval",
            "noop",
            "verbose",
            "quiet",
            "docker",
        ):
            options[name] = getattr(args, name)
        cwd = previous["cwd"]
    else:
        options = public_options(args)
        cwd = args._cwd
    options["subcommand2"] = args.subcommand2
    options["home"] = str(Path(context.environment.home).resolve())
    for name in CONTROL_OPTIONS:
        options[name] = None if name in ("session", "fork_until") else False
    label_base = getattr(args, "_rerun_label_base", None) if not args.label else args.label
    if not label_base:
        label_base = previous.get("label_base", session.label) if previous else session.label
    command = {"version": 1, "options": options, "cwd": cwd, "argv": args._argv, "label_base": label_base}
    session.dir.mkdir(parents=True, exist_ok=True)
    path = session.dir / "command.yml"
    temporary = path.with_suffix(".yml.tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(command, handle)
    temporary.replace(path)
    (session.dir / "label.txt").write_text(session.label, encoding="utf-8")


def rerun(args):
    # Discovery needs only atomic command metadata, not dependency/extension
    # initialization. Enter the workspace once, for the actual fresh execution.
    context = flow_context(args)
    source = context.find_session(source_selector(args, "rerun"))
    command = read_command(source)
    if command is None:
        raise RuntimeError("This session has no recorded CLI command; start once with the original arguments")
    options = merge_options(command["options"], args)
    stage = getattr(args, "subcommand2", None) or options["subcommand2"]
    fresh = args._parser.parse_args(["flow", stage])
    for name, value in options.items():
        if name in vars(fresh) and name not in DISPATCH_OPTIONS:
            setattr(fresh, name, value)
    explicit = args._explicit
    # A fresh session must never inherit the source's artifact destination.
    fresh.dest = args.dest if "dest" in explicit else None
    fresh.label = args.label if "label" in explicit else ""
    fresh.home = str(Path(context.environment.home).resolve())
    if fresh.dest:
        destination = Path(fresh.dest).resolve()
        if destination.exists() and (not destination.is_dir() or any(destination.iterdir())):
            raise ValueError("Rerun destination must be empty; choose a fresh directory")
        fresh.dest = str(destination)
    fresh._rerun_source = True
    fresh._rerun_label_base = command.get("label_base", source.label)
    fresh._argv = args._argv
    fresh._cwd = command["cwd"]
    fresh._parser = args._parser
    fresh._explicit = set(options) - CONTROL_OPTIONS
    if not Path(fresh._cwd).is_dir():
        raise RuntimeError(f"The recorded working directory no longer exists: {fresh._cwd}")
    previous_cwd = Path.cwd()
    try:
        os.chdir(fresh._cwd)
        handle_logging_flags(fresh)
        fresh.flow_func(fresh)
    finally:
        os.chdir(previous_cwd)
