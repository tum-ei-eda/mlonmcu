#
# Copyright (c) 2026 TUM Department of Electrical and Computer Engineering.
#
# This file is part of MLonMCU.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
#
"""Apply a session postprocess to an archived MLonMCU session."""

from ast import literal_eval
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import yaml

from mlonmcu.artifact import Artifact, ArtifactFormat
from mlonmcu.cli.common import add_common_options, add_context_options
from mlonmcu.cli.helper.parse import extract_config
from mlonmcu.context.context import MlonMcuContext
from mlonmcu.report import Report
from mlonmcu.session.postprocess import get_postprocesses
from mlonmcu.session.postprocess.postprocess import RunPostprocess, SessionPostprocess

# These columns are produced by Run.get_report().  A report is persisted as one
# dataframe, so use the known boundaries to recreate the three report sections
# expected by session postprocesses.
PRE_COLUMNS = {
    "Session", "SourceRun", "Run", "Model", "Frontend", "PolyBench Dataset",
    "Framework", "Backend", "Platform", "Target"
}
POST_COLUMNS = {"Features", "Config", "Postprocesses", "Stages", "Comment", "Failing", "Reason"}

COREV_SUMMARY_COLUMNS = {
    scope + metric
    for scope in ("Global", "Frontend")
    for metric in ("XCVCounts", "XCVExtCounts", "XCVExtCoverage")
}
POST_COLUMNS.update(COREV_SUMMARY_COLUMNS)


def saved_report_path(session_dir):
    for name in ("report.csv", "report.xlsx"):
        path = session_dir / name
        if path.is_file():
            return path
    raise RuntimeError(f"Saved report does not exist in {session_dir}")


def load_report(path):
    """Load a persisted report and restore its pre/main/post dataframe layout."""
    path = Path(path)
    if path.suffix == ".csv":
        df = pd.read_csv(path)
    elif path.suffix in {".xlsx", ".xls"}:
        df = pd.read_excel(path)
    else:
        raise ValueError(f"Unsupported report format: {path.suffix}")

    def restore_collection(value):
        if isinstance(value, str) and value.startswith(("{", "[")):
            try:
                return literal_eval(value)
            except (ValueError, SyntaxError):
                pass  # Keep custom representations from older or plugin-generated reports.
        return value

    for column in ("Config", "Features", "Postprocesses", "Stages"):
        if column in df:
            df[column] = df[column].map(restore_collection)

    report = Report()
    report.pre_df = df[[column for column in df.columns if column in PRE_COLUMNS]].copy()
    report.post_df = df[[column for column in df.columns if column in POST_COLUMNS]].copy()
    report.main_df = df[[column for column in df.columns if column not in PRE_COLUMNS | POST_COLUMNS]].copy()
    return report


def get_session_artifacts(session_dir):
    """Restore the session metadata artifacts supplied to session postprocesses."""
    artifacts = []
    for name, flag in (("label.txt", "label"), ("timestamp.txt", "timestamp")):
        path = Path(session_dir) / name
        if path.is_file():
            artifacts.append(Artifact(name, path=path, fmt=ArtifactFormat.PATH, flags=(flag,)))
    return artifacts


def get_run_artifacts(run_dir):
    """Restore the artifact paths and flags recorded for an archived run."""
    artifacts_file = Path(run_dir) / "artifacts.yml"
    if not artifacts_file.is_file():
        return []
    with open(artifacts_file, "r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    artifacts = []
    for item in data.get("artifacts", []):
        path = item.get("path")
        if path is None:
            path = Path(run_dir) / item["name"]
        else:
            path = Path(path)
        local = Path(run_dir) / item["name"]
        if local.is_file():
            path = local
        if path.exists():
            # Artifact contents are not saved in artifacts.yml. PATH preserves
            # the on-disk artifact while retaining the flags used by run
            # postprocesses to locate their inputs.
            artifacts.append(
                Artifact(item["name"], path=path, fmt=ArtifactFormat.PATH, flags=tuple(item.get("flags", [])))
            )
    return artifacts


def apply_run_postprocess(postprocess, report, session_dir):
    """Apply a run postprocess to every row of an archived session report."""
    run_ids = report.pre_df["Run"] if "Run" in report.pre_df else report.main_df.index
    for row, run_id in enumerate(run_ids):
        run_report = Report()
        run_report.pre_df = report.pre_df.iloc[[row]].copy()
        run_report.main_df = report.main_df.iloc[[row]].copy()
        run_report.post_df = report.post_df.iloc[[row]].copy()
        run_dir = Path(session_dir) / "runs" / str(run_id)
        artifacts = postprocess.post_run(run_report, get_run_artifacts(run_dir)) or []
        for artifact in artifacts:
            target = run_dir / artifact.name
            if target.is_symlink():
                # Replace a linked input locally when regenerating a run artifact.
                with TemporaryDirectory(dir=run_dir) as tmp:
                    artifact.export(Path(tmp))
                    (Path(tmp) / artifact.name).replace(target)
                    artifact.path = target
            else:
                artifact.export(run_dir)
        if artifacts:
            manifest = run_dir / "artifacts.yml"
            data = (yaml.safe_load(manifest.read_text()) or {}) if manifest.is_file() else {}
            names = {artifact.name for artifact in artifacts}
            retained = [item for item in data.get("artifacts", []) if item["name"] not in names]
            data["artifacts"] = retained + [artifact.serialize() for artifact in artifacts]
            with TemporaryDirectory(dir=run_dir) as tmp:
                updated = Path(tmp) / manifest.name
                updated.write_text(yaml.safe_dump(data), encoding="utf-8")
                updated.replace(manifest)
        for attr, run_df in (
            ("pre_df", run_report.pre_df),
            ("main_df", run_report.main_df),
            ("post_df", run_report.post_df),
        ):
            report_df = getattr(report, attr)
            new_columns = run_df.columns.difference(report_df.columns)
            if len(new_columns) > 0:
                report_df = pd.concat(
                    [report_df, pd.DataFrame(pd.NA, index=report_df.index, columns=new_columns)], axis=1
                )
                setattr(report, attr, report_df)
            report_df.loc[report_df.index[row], run_df.columns] = run_df.iloc[0].values


def add_postprocess_options(parser):
    postprocess_parser = parser.add_argument_group("postprocess options")
    postprocess_parser.add_argument(
        "postprocess",
        choices=get_postprocesses().keys(),
        nargs="+",
        help="Session postprocess to apply",
    )
    source = postprocess_parser.add_mutually_exclusive_group()
    source.add_argument(
        "-s",
        "--session",
        metavar="SESSION",
        type=int,
        default=-1,
        help="Saved session id to postprocess (default: latest session)",
    )
    source.add_argument("--session-dir", type=Path, help="Archived or combined report directory")
    postprocess_parser.add_argument(
        "-o",
        "--output",
        metavar="REPORT",
        type=Path,
        default=None,
        help="Write the postprocessed report to REPORT instead of the saved session report",
    )
    postprocess_parser.add_argument(
        "--print-report",
        action="store_true",
        help="Print the postprocessed report to stdout",
    )


def get_parser(subparsers):
    """Define the parser for the postprocess subcommand."""
    parser = subparsers.add_parser("postprocess", description="Apply a postprocess to a saved MLonMCU session.")
    parser.set_defaults(func=handle)
    add_common_options(parser)
    add_context_options(parser)
    # Keep the regular configuration syntax: -c filter_cols.drop=Config.
    parser.add_argument("-c", "--config", metavar="KEY=VALUE", nargs="+", action="append")
    add_postprocess_options(parser)
    return parser


def handle(args):
    with MlonMcuContext(path=args.home, deps_lock="read") as context:
        session_dir = args.session_dir
        if session_dir is None:
            session_dir = context.find_session(None if args.session == -1 else args.session).dir
        report_path = saved_report_path(session_dir)
        report = load_report(report_path)
        config, _ = extract_config(args)
        output = Path(args.output) if args.output is not None else report_path
        output.parent.mkdir(parents=True, exist_ok=True)
        session_artifacts = get_session_artifacts(session_dir)
        for name in args.postprocess:
            postprocess_cls = get_postprocesses()[name]
            postprocess = postprocess_cls(config={**context.environment.vars, **config})
            if isinstance(postprocess, SessionPostprocess):
                artifacts = postprocess.post_session(report, session_artifacts) or []
                session_artifacts.extend(artifacts)
                for artifact in artifacts:
                    artifact.export(output.parent)
            elif isinstance(postprocess, RunPostprocess):
                apply_run_postprocess(postprocess, report, session_dir)
            else:
                raise RuntimeError(f"Unsupported postprocess type: {type(postprocess).__name__}")

        report.export(output)
        if args.print_report:
            print(report.df)
