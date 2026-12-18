"""Combine archived session reports for offline postprocessing."""

from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

from mlonmcu.cli.common import add_common_options, add_context_options
from mlonmcu.cli.postprocess import COREV_SUMMARY_COLUMNS, load_report, saved_report_path
from mlonmcu.context.context import MlonMcuContext
from mlonmcu.report import Report


def combine_sessions(sessions, destination):
    destination = Path(destination).resolve()
    if destination.exists():
        raise FileExistsError(f"Combined report directory already exists: {destination}")
    if len({s.dir.resolve() for s in sessions}) != len(sessions):
        raise ValueError("A source session was selected more than once")
    if any(destination.is_relative_to(s.dir.resolve()) for s in sessions):
        raise ValueError("Choose a destination outside the source sessions")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        archive = Path(tmp) / "combined"
        runs = archive / "runs"
        runs.mkdir(parents=True)
        combined = Report()
        next_run = 0
        for session in sessions:
            report = load_report(saved_report_path(session.dir))
            if "Run" not in report.pre_df:
                raise ValueError(f"Report in {session.dir} has no Run column")
            source_runs = report.pre_df["Run"]
            run_ids = {}
            for source_id in source_runs.unique():
                if int(source_id) != source_id or source_id < 0:
                    raise ValueError(f"Invalid run ID {source_id} in {session.dir}")
                source = session.dir / "runs" / str(int(source_id))
                if not source.is_dir():
                    raise FileNotFoundError(f"Missing archived run: {source}")
                target = runs / str(next_run)
                target.mkdir()
                # Link the inputs, keeping a private directory for new run artifacts.
                for entry in source.iterdir():
                    (target / entry.name).symlink_to(entry.absolute(), target_is_directory=entry.is_dir())
                run_ids[source_id] = next_run
                next_run += 1
            report.pre_df["Session"] = session.idx
            report.pre_df["SourceRun"] = source_runs
            report.pre_df["Run"] = source_runs.map(run_ids)
            report.post_df = report.post_df.drop(columns=COREV_SUMMARY_COLUMNS, errors="ignore")
            combined.add(report)

        combined.export(archive / "report.csv")
        (archive / "label.txt").write_text(destination.name, encoding="utf-8")
        (archive / "timestamp.txt").write_text(datetime.now().strftime("%Y%m%dT%H%M%S"), encoding="utf-8")
        archive.rename(destination)


def handle(args):
    with MlonMcuContext(path=args.home, deps_lock="read") as context:
        sessions = [context.find_session(selector) for selector in args.sessions]
        combine_sessions(sessions, args.output)
    print(f"Combined report: {args.output / 'report.csv'}")


def get_parser(subparsers):
    parser = subparsers.add_parser("combine", help="Combine saved sessions for later postprocessing")
    parser.set_defaults(func=handle)
    add_common_options(parser)
    add_context_options(parser)
    parser.add_argument("sessions", nargs="+", metavar="SESSION", help="Source session ID or label")
    parser.add_argument("-o", "--output", required=True, type=Path, help="New combined report directory")
    return parser
