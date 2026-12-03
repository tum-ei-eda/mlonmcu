# Copyright (c) 2026 TUM Department of Electrical and Computer Engineering.
# SPDX-License-Identifier: Apache-2.0
"""Materialize committed parent artifacts into an independent child session."""

import copy
import hashlib
import json
from pathlib import Path
import shutil
from types import SimpleNamespace

import filelock
import yaml

from . import checkpoint
from .run import RunInitializer, RunStage


def _empty(initializer):
    return {
        "version": checkpoint.VERSION,
        "status": "ready",
        "pipeline": initializer.pipeline.serialize(),
        "completed": [],
        "active_stages": [],
        "config": initializer.config or {},
        "run_config": {},
        "components": {},
        "artifacts": {},
        "parents": [],
        "times": {},
        "failing": False,
        "reason": None,
        "failed_stage": None,
        "report": None,
        "extensions": {},
    }


def _select(initializer, directory, until, manifest_status):
    path = directory / "checkpoint.json"
    if not path.is_file():
        if manifest_status == "stopped" or (directory / "checkpoint_required").exists():
            raise RuntimeError(f"Cannot fork: missing checkpoint {path}")
        if until is not None and initializer.pipeline.resolve(until) != RunStage.NOP:
            raise RuntimeError(f"Cannot inherit {until}: run {initializer.idx} has no completed stages")
        return _empty(initializer), []
    current = checkpoint.read(path)
    if current["pipeline"] != initializer.pipeline.serialize():
        raise RuntimeError(f"Cannot fork run {initializer.idx}: pipeline differs from checkpoint")
    selected = current
    if until is not None and initializer.pipeline.resolve(until) != RunStage.DONE:
        endpoint = initializer.pipeline.resolve(until)
        prefix = initializer.pipeline.through(until) if endpoint != RunStage.NOP else []
        required = {stage.name for stage in prefix}.intersection(current["active_stages"])
        if required - set(current["completed"]):
            raise RuntimeError(f"Cannot inherit {until}: run {initializer.idx} has not completed that prefix")
        kept = [stage.name for stage in prefix if stage.name in current["completed"]]
        if kept == current["completed"]:
            selected = current
        else:
            stage = kept[-1].lower() if kept else "nop"
            history = directory / "stage_checkpoints" / f"{stage}.json"
            if not history.is_file():
                raise RuntimeError(
                    f"Cannot inherit {until}: historical stage checkpoint is unavailable for run {initializer.idx}"
                )
            selected = checkpoint.read(history)
            if selected["pipeline"] != current["pipeline"] or selected["completed"] != kept:
                raise RuntimeError(f"Cannot inherit {until}: historical checkpoint does not match the selected prefix")
    histories = []
    for path in sorted((directory / "stage_checkpoints").glob("*.json")):
        data = checkpoint.read(path)
        if data["pipeline"] == selected["pipeline"] and set(data["completed"]) <= set(selected["completed"]):
            histories.append((path.name, data))
    return selected, histories


def _validate(data):
    for variants in data["artifacts"].values():
        for items in variants.values():
            for item in items:
                name = Path(item["name"])
                if name.is_absolute() or ".." in name.parts:
                    raise RuntimeError(f"Cannot fork non-relative artifact name: {name}")
                path = Path(item["path"])
                if not path.exists():
                    raise RuntimeError(f"Cannot fork: missing artifact {path}")
                from mlonmcu.artifact import ArtifactFormat

                if item["fmt"] in (ArtifactFormat.MLF.value, ArtifactFormat.ARCHIVE.value):
                    import tarfile
                    import zipfile

                    names = []
                    if tarfile.is_tarfile(path):
                        with tarfile.open(path) as archive:
                            for member in archive.getmembers():
                                names.append(member.name)
                                if member.issym() or member.islnk():
                                    names.append(member.linkname)
                    elif zipfile.is_zipfile(path):
                        with zipfile.ZipFile(path) as archive:
                            names = archive.namelist()
                    if any(Path(name).is_absolute() or ".." in Path(name).parts for name in names):
                        raise RuntimeError(f"Cannot fork archive with non-relative members: {path}")
                if item.get("sha256") is not None:
                    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
                        raise RuntimeError(f"Cannot fork: changed artifact {path}")


def _relocate(value, old_root, new_root, artifacts):
    if isinstance(value, Path):
        return Path(_relocate(str(value), old_root, new_root, artifacts))
    if isinstance(value, str):
        if value in artifacts:
            return str(artifacts[value])
        # Handles paths embedded in compiler flags and semicolon-separated defs,
        # without confusing session 1 with session 10.
        if value == str(old_root):
            return str(new_root)
        return value.replace(str(old_root) + "/", str(new_root) + "/")
    if isinstance(value, dict):
        return {key: _relocate(item, old_root, new_root, artifacts) for key, item in value.items()}
    if isinstance(value, list):
        return [_relocate(item, old_root, new_root, artifacts) for item in value]
    if isinstance(value, tuple):
        return tuple(_relocate(item, old_root, new_root, artifacts) for item in value)
    if isinstance(value, set):
        return {_relocate(item, old_root, new_root, artifacts) for item in value}
    return value


def _materialize(data, old_root, new_root, run_dir, child_id, copied):
    """Copy files without sharing writable inodes; relocate checkpoint references."""
    mappings = {}
    for variants in data["artifacts"].values():
        for items in variants.values():
            for item in items:
                source = Path(item["path"]).resolve()
                if source.is_relative_to(old_root):
                    destination = new_root / source.relative_to(old_root)
                else:
                    digest = hashlib.sha256(str(source).encode()).hexdigest()
                    destination = run_dir / "inherited_artifacts" / digest / source.name
                if source not in copied:
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    if source.is_dir():
                        shutil.copytree(source, destination)
                    else:
                        shutil.copy2(source, destination)
                    copied[source] = destination
                mappings[item["path"]] = copied[source]
    result = _relocate(copy.deepcopy(data), old_root, new_root, mappings)
    # Report JSON is encoded separately; replace paths in the decoded values.
    if data["report"] is not None:
        result["report"] = {}
        for name, encoded in data["report"].items():
            table = _relocate(json.loads(encoded), old_root, new_root, mappings)
            if name == "pre_df" and "Session" in table["columns"]:
                column = table["columns"].index("Session")
                for row in table["data"]:
                    row[column] = child_id
            result["report"][name] = json.dumps(table)
    _validate(result)
    result["materialized"] = True
    result.update(
        status="complete" if result["completed"] else "ready",
        failing=False,
        reason=None,
        reason_text=None,
        failed_stage=None,
    )
    return result


def _isolate_platforms(data, run_dir):
    # Never carry a caller-supplied mutable project/build directory into a child.
    for key, state in data["components"].items():
        if not key.startswith("platforms:"):
            continue
        name = key.split(":", 1)[1]
        for field in ("build_dir", "project_dir"):
            if state.get("config", {}).get(field) is not None:
                value = str(run_dir / name)
                state["config"][field] = value
                data["config"][f"{name}.{field}"] = value


def _override(data, initializer, overrides):
    data["config"].update(overrides)
    named = {
        "model": initializer.model_name,
        "backend": initializer.backend_name,
        "framework": initializer.framework_name,
        "target": initializer.target_name,
    }
    for key, value in overrides.items():
        if "." not in key:
            continue
        prefix, option = key.split(".", 1)
        if prefix == "run":
            data["run_config"][option] = value
        for name, state in data["components"].items():
            component_name = name.split(":", 1)[1] if ":" in name else named.get(name)
            if component_name == prefix:
                state.setdefault("config", {})[option] = value


def fork_session(context, selector, *, label="", config=None, dest=None, until=None):
    source = context.find_session(selector)
    old_root = source.dir.resolve()
    overrides = config or {}
    run_overrides = {
        key: value
        for key, value in overrides.items()
        if not key.startswith("session.") and key not in ("runs_per_stage", "print_report")
    }
    if run_overrides and until is None:
        raise ValueError("Run configuration changes require --fork-until before the affected stages")
    destination = Path(dest).resolve() if dest is not None else None
    if destination is not None:
        if destination == old_root or destination.is_relative_to(old_root):
            raise ValueError("Fork destination must be separate from the parent session")
        if destination.exists() and (not destination.is_dir() or any(destination.iterdir())):
            raise ValueError("Fork destination must be empty")
    lock = filelock.FileLock(str(old_root / ".lock"))
    try:
        lock.acquire(timeout=0)
    except filelock.Timeout as err:
        raise RuntimeError("Cannot fork a session while it is running") from err
    child = None
    try:
        if (old_root / "fork_incomplete").exists():
            raise RuntimeError("Cannot fork an incomplete fork; select its original parent")
        manifest_path = old_root / "session.yml"
        if not manifest_path.is_file():
            raise RuntimeError("Cannot fork: parent has no persistent checkpoint manifest")
        saved = yaml.safe_load(manifest_path.read_text())
        if saved.get("version") != 1:
            raise RuntimeError("Cannot fork: unsupported parent checkpoint version")
        initializers = RunInitializer.from_file(manifest_path)
        planned = []
        for initializer in initializers:
            data, histories = _select(initializer, old_root / "runs" / str(initializer.idx), until, saved["status"])
            _validate(data)
            for _, history in histories:
                _validate(history)
            planned.append((initializer, data, histories))
        session_config = {f"session.{key}": value for key, value in saved["config"].items()}
        session_config.update(overrides)
        executor = session_config.get("session.executor", "thread_pool")
        if executor not in ("thread_pool", "process_pool"):
            raise ValueError("Fork continuation supports thread_pool and process_pool executors")
        child = context.create_session(label=label, config=session_config, dest=destination)
        base_label = label or saved.get("parent", {}).get("label_base", source.label)
        if not label:
            child.label = f"{base_label}_fork_{child.idx}"
        child.parent = {
            "id": source.idx,
            "label": source.label,
            "directory": str(old_root),
            "policy": "copy",
            "until": until,
            "label_base": base_label,
        }
        child.recovering = True  # Preserve parent run IDs while continuing child runs.
        child.open()
        marker = child.dir / "fork_incomplete"
        marker.touch()
        copied = {}
        new_root = child.dir.resolve()
        for initializer, data, histories in planned:
            run_dir = new_root / "runs" / str(initializer.idx)
            run_dir.mkdir(parents=True, exist_ok=True)
            for name, history in histories:
                relocated = _materialize(history, old_root, new_root, run_dir, child.idx, copied)
                directory = run_dir / "stage_checkpoints"
                directory.mkdir(exist_ok=True)
                path = directory / name
                path.write_text(json.dumps(checkpoint.encode(relocated)))
            relocated = _materialize(data, old_root, new_root, run_dir, child.idx, copied)
            _isolate_platforms(relocated, run_dir)
            _override(relocated, initializer, overrides)
            _isolate_platforms(relocated, run_dir)
            checkpoint.publish(SimpleNamespace(dir=run_dir), relocated)
            initializer.config = relocated["config"]
            initializer.checkpoint = str(run_dir / "checkpoint.json")
            initializer.skip_processing = False
            child.add_run(initializer)
        for fmt in ("csv", "xlsx"):
            report = old_root / f"report.{fmt}"
            if report.is_file():
                shutil.copy2(report, new_root / f"parent_report.{fmt}")
        command_path = old_root / "command.yml"
        if command_path.is_file():
            command = yaml.safe_load(command_path.read_text())
            command["label_base"] = child.label
            (new_root / "command.yml").write_text(yaml.safe_dump(command))
        child._save_manifest(saved["until"], "stopped")
        marker.unlink()
        return child
    except BaseException:
        if child is not None and child.active:
            child.close(err=True)
        raise
    finally:
        lock.release()
        Path(lock.lock_file).unlink(missing_ok=True)
