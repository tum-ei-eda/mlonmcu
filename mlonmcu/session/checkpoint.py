# Copyright (c) 2026 TUM Department of Electrical and Computer Engineering.
# SPDX-License-Identifier: Apache-2.0
"""Versioned, data-only checkpoints for continuing runs in their original directories."""

import json
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from mlonmcu.artifact import Artifact, ArtifactFormat
from mlonmcu.report import Report
from .stage import STAGES, stage_key

VERSION = 1


def encode(value):
    if isinstance(value, Path):
        return {"__checkpoint_type__": "path", "value": str(value)}
    if isinstance(value, bytes):
        import base64

        return {"__checkpoint_type__": "bytes", "value": base64.b64encode(value).decode("ascii")}
    if isinstance(value, np.ndarray):
        return {"__checkpoint_type__": "array", "value": encode(value.tolist()), "dtype": str(value.dtype)}
    if isinstance(value, np.generic):
        return encode(value.item())
    if isinstance(value, tuple):
        return {"__checkpoint_type__": "tuple", "value": [encode(item) for item in value]}
    if isinstance(value, set):
        return {"__checkpoint_type__": "set", "value": [encode(item) for item in value]}
    if isinstance(value, list):
        return [encode(item) for item in value]
    if isinstance(value, dict):
        if not all(isinstance(key, str) for key in value):
            raise TypeError("Checkpoint dictionaries require string keys")
        return {key: encode(item) for key, item in value.items()}
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    raise TypeError(f"Unsupported checkpoint value: {type(value).__name__}")


def decode(value):
    if isinstance(value, list):
        return [decode(item) for item in value]
    if not isinstance(value, dict):
        return value
    kind = value.get("__checkpoint_type__")
    if kind == "path":
        return Path(value["value"])
    if kind == "bytes":
        import base64

        return base64.b64decode(value["value"], validate=True)
    if kind == "array":
        return np.array(decode(value["value"]), dtype=value["dtype"])
    if kind == "tuple":
        return tuple(decode(item) for item in value["value"])
    if kind == "set":
        return set(decode(item) for item in value["value"])
    return {key: decode(item) for key, item in value.items()}


def read(path):
    try:
        with Path(path).open(encoding="utf-8") as handle:
            data = decode(json.load(handle))
        if not isinstance(data, dict) or data.get("version") != VERSION:
            raise ValueError("unsupported version")
        required = {
            "status",
            "pipeline",
            "completed",
            "active_stages",
            "config",
            "run_config",
            "components",
            "artifacts",
            "parents",
            "times",
            "failing",
            "reason",
            "failed_stage",
            "report",
        }
        if required - data.keys() or data["status"] not in ("ready", "running", "complete", "failed"):
            raise ValueError("incomplete or invalid checkpoint")
        return data
    except (OSError, ValueError, TypeError) as err:
        raise RuntimeError(f"Cannot restore checkpoint {path}: {err}") from err


def components(run):
    return {
        **{
            name: obj for name in ("model", "backend", "framework", "target") if (obj := getattr(run, name)) is not None
        },
        **{
            f"{kind}:{obj.name}": obj
            for kind in ("frontends", "platforms", "features", "postprocesses")
            for obj in getattr(run, kind)
        },
    }


def file_digest(path):
    """Hash a file-backed artifact without loading an entire trace into memory."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write(run, status):
    """Publish completion only after all artifacts and component state are durable."""
    if run.dir is None or not getattr(run, "checkpoint_enabled", False):
        return
    path = run.dir / "checkpoint.json"
    if status == "failed" and path.is_file():
        # A failed stage may have mutated component config or extension state.
        # Keep the pre-stage snapshot and record only the failure outcome.
        data = read(path)
        data.update(
            status="failed",
            failing=True,
            reason=str(run.reason),
            reason_text=run.get_reason_text(),
            failed_stage=run.failed_stage,
        )
        publish(run, data)
        return
    artifacts = {}
    for stage in run.completed_stages:
        if stage not in run.pipeline.specs:
            continue
        run.export_stage(stage, optional=True)
        variants = {}
        for variant, items in run.artifacts_per_stage.get(stage, {}).items():
            variants[variant] = []
            for artifact in items:
                item = artifact.serialize()
                item["data"] = artifact.data
                if artifact.path is None or not Path(artifact.path).exists():
                    raise RuntimeError(f"Cannot checkpoint missing artifact: {artifact.name}")
                # Built-in stages may export identically named files into the
                # same directory. Keep immutable payloads for earlier stages.
                if artifact.fmt != ArtifactFormat.PATH:
                    payload = (
                        artifact.content.encode("utf-8")
                        if artifact.fmt in (ArtifactFormat.TEXT, ArtifactFormat.SOURCE)
                        else artifact.raw
                    )
                    digest = hashlib.sha256(payload).hexdigest()
                    blob = run.dir / "checkpoint_artifacts" / digest / Path(artifact.name).name
                    if not blob.is_file():
                        blob.parent.mkdir(parents=True, exist_ok=True)
                        exported = run.stage_directory(stage, variant) / artifact.name
                        # A later stage can already have replaced this filename.
                        # Only share an inode when it holds this exact version.
                        if exported.is_file() and not exported.is_symlink() and exported.read_bytes() == payload:
                            blob.hardlink_to(exported)
                        else:
                            temporary_blob = blob.with_name(blob.name + ".tmp")
                            temporary_blob.write_bytes(payload)
                            temporary_blob.chmod(Path(artifact.path).stat().st_mode & 0o777)
                            temporary_blob.replace(blob)
                    item["path"] = str(blob.resolve())
                    item["sha256"] = digest
                else:
                    item["path"] = str(Path(artifact.path).resolve())
                    if Path(artifact.path).is_file():
                        item["sha256"] = file_digest(artifact.path)
                variants[variant].append(item)
        artifacts[stage.name] = variants
    component_state = {}
    for key, obj in components(run).items():
        component_state[key] = {name: getattr(obj, name) for name in ("config", "definitions") if hasattr(obj, name)}
    report = None
    if run.report is not None:
        report = {name: getattr(run.report, name).to_json(orient="split") for name in ("pre_df", "main_df", "post_df")}
    data = {
        "version": VERSION,
        "status": status,
        "pipeline": run.pipeline.serialize(),
        "completed": [stage.name for stage in run.completed_stages if stage in run.pipeline.specs],
        "active_stages": [stage.name for stage in run.pipeline.stages if run.has_stage(stage)],
        "config": run.config,
        "run_config": run.run_config,
        "components": component_state,
        "artifacts": artifacts,
        "parents": [
            [key[0].name, key[1], parent[0].name if parent[0] else None, parent[1]]
            for key, parent in run.sub_parents.items()
        ],
        "times": {stage.name: times for stage, times in run.times.items()},
        "failing": run.failing,
        "reason": str(run.reason) if run.reason is not None else None,
        "reason_text": run.get_reason_text(),
        "failed_stage": run.failed_stage,
        "report": report,
        "extensions": {
            stage.name: STAGES[run.pipeline.specs[stage]["uses"]]().checkpoint_state(run)
            for stage in run.completed_stages
            if stage in run.pipeline.specs
        },
    }
    publish(run, data)


def publish(run, data):
    path = run.dir / "checkpoint.json"
    temporary = path.with_suffix(".json.tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(encode(data), handle)
        handle.flush()
        import os

        os.fsync(handle.fileno())
    temporary.replace(path)
    if data["completed"]:
        (run.dir / "checkpoint_required").touch(exist_ok=True)
    if data["status"] in ("ready", "complete"):
        stage = data["completed"][-1].lower() if data["completed"] else "nop"
        history = run.dir / "stage_checkpoints" / f"{stage}.json"
        history.parent.mkdir(exist_ok=True)
        pending = history.with_suffix(".json.tmp")
        # Preserve state at the boundary, rather than trimming a later snapshot
        # whose component config/extension state may have changed since then.
        pending.write_bytes(path.read_bytes())
        pending.replace(history)


def restore(run, path):
    """Restore recorded results without invoking any completed implementation."""
    data = read(path)
    if data["pipeline"] != run.pipeline.serialize():
        raise RuntimeError("Checkpoint pipeline differs from the saved run initializer")
    artifacts = {}
    for name in data["completed"]:
        stage = run.pipeline.resolve(name)
        variants = {}
        for variant, items in data["artifacts"].get(name, {}).items():
            variants[variant] = []
            for saved in items:
                item = dict(saved)
                artifact_path = Path(item["path"])
                if not artifact_path.exists():
                    raise RuntimeError(f"Cannot restore {name}: missing artifact {artifact_path}")
                expected_digest = item.pop("sha256", None)
                is_path = item["fmt"] == ArtifactFormat.PATH.value
                payload = None if is_path else artifact_path.read_bytes()
                if expected_digest is not None:
                    digest = file_digest(artifact_path) if is_path else hashlib.sha256(payload).hexdigest()
                    if digest != expected_digest:
                        raise RuntimeError(f"Cannot restore {name}: changed artifact {artifact_path}")
                item["path"] = artifact_path
                item["fmt"] = ArtifactFormat(item["fmt"])
                if item["fmt"] in (ArtifactFormat.TEXT, ArtifactFormat.SOURCE):
                    item["content"] = payload.decode("utf-8")
                elif item["fmt"] != ArtifactFormat.PATH:
                    item["raw"] = payload
                artifact = Artifact(**item)
                artifact._checkpoint_restored = True
                variants[variant].append(artifact)
        artifacts[stage] = variants
    run.config.update(data["config"])
    run.run_config.update(data["run_config"])
    for key, state in data["components"].items():
        obj = components(run).get(key)
        if obj is None:
            raise RuntimeError(f"Missing checkpoint component: {key}")
        for name, value in state.items():
            setattr(obj, name, value)
    run.artifacts_per_stage = artifacts
    for stage in run.pipeline.stages:
        run.completed[stage] = stage.name in data["completed"]
    run.sub_parents = {
        (stage_key(stage), variant): (stage_key(parent) if parent else None, parent_variant)
        for stage, variant, parent, parent_variant in data["parents"]
    }
    run.sub_names = list(dict.fromkeys(variant for items in artifacts.values() for variant in items))
    run.times = {stage_key(stage): value for stage, value in data["times"].items()}
    run.failing = data["failing"]
    run.reason = data["reason"]
    run._restored_reason_text = data.get("reason_text")
    run.failed_stage = data["failed_stage"]
    if data["report"] is not None:
        from io import StringIO

        run.report = Report()
        for name, value in data["report"].items():
            setattr(run.report, name, pd.read_json(StringIO(value), orient="split", dtype=False, convert_dates=False))
    if data.get("materialized"):
        # Consumers may read exported metadata/code directories, not only the
        # bound Artifact.path objects. Populate these before extension hooks.
        for stage in run.completed_stages:
            run.export_stage(stage, optional=True)
    for name, state in data.get("extensions", {}).items():
        stage = run.pipeline.resolve(name)
        STAGES[run.pipeline.specs[stage]["uses"]]().restore_state(run, state)
    return data
