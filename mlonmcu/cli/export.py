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
"""Command line subcommand for exporting session and runs."""

from mlonmcu.context.context import MlonMcuContext, EXPORT_ARCHIVES

from mlonmcu.cli.common import (
    add_common_options,
    add_context_options,
)


def add_export_options(parser):
    export_parser = parser.add_argument_group("export options")
    export_parser.add_argument(
        "destination",
        nargs="?",
        default=None,
        help="Output directory or archive (.zip, .tar, .tar.gz, .tar.xz). Defaults to exported.zip.",
    )
    export_parser.add_argument("--format", choices=("zip", "tar"), help="Archive format (default: infer from filename)")
    export_parser.add_argument("--compression", choices=("gz", "xz"), help="Compress the TAR archive with gzip or xz")
    export_parser.add_argument(
        "--no-checkpoints", action="store_true", help="Exclude run checkpoint metadata and saved checkpoint payloads"
    )
    export_parser.add_argument(
        "-f",
        "--force",
        default=False,
        action="store_true",
        help="Overwrite files if the destination already exists (DANGEROUS)",
    )
    export_parser.add_argument(
        "-l",
        "--list",
        default=False,
        action="store_true",
        help="Print a summary of all available sessions and runs",
    )
    export_parser.add_argument(
        "-s",
        "--session",
        metavar="SESSION",
        type=int,
        nargs="?",
        default=None,
        const=-1,
        action="append",
        help="Which session(s) should be exported (default: latest session id)",
    )
    export_parser.add_argument(
        "-r",
        "--run",
        metavar="RUN",
        type=int,
        nargs="?",
        default=None,
        const=-1,
        action="append",
        help="Which run(s) should be exported (default: all runs of the selected session/latest run id)",
    )
    export_parser.add_argument(
        "--label",
        metavar="LABEL",
        type=str,
        nargs="?",
        default=None,
        action="append",
        help="Session-labels used to lookup runs",
    )


def get_parser(subparsers):
    """ "Define and return a subparser for the cleanup subcommand."""
    parser = subparsers.add_parser("export", description="Export session/run artifacts to a directory/archive.")
    parser.set_defaults(func=handle, export_parser=parser)
    add_common_options(parser)
    add_context_options(parser)
    add_export_options(parser)
    return parser


def archive_destination(args):
    dest = args.destination
    if not args.format and not args.compression:
        return dest or "exported.zip"
    dest = dest or "exported"
    suffix = next((ext for ext in EXPORT_ARCHIVES if dest.endswith(ext)), "")
    fmt = args.format or ("zip" if suffix == ".zip" else "tar")
    if suffix and not suffix.startswith("." + fmt):
        args.export_parser.error("archive format conflicts with destination extension")
    if args.compression and fmt != "tar":
        args.export_parser.error("--compression requires a TAR archive")
    if args.compression and suffix.startswith(".tar.") and suffix != ".tar." + args.compression:
        args.export_parser.error("compression conflicts with destination extension")
    if not suffix:
        dest += "." + fmt
    if args.compression and not dest.endswith("." + args.compression):
        dest += "." + args.compression
    return dest


def handle(args):
    with MlonMcuContext(path=args.home, deps_lock="read") as context:
        if args.list:
            context.print_summary(sessions=True, runs=True, labels=True)
            return 0
        dest = archive_destination(args)
        interactive = not args.force
        sids = args.session
        rids = args.run
        labels = args.label
        context.export(
            dest,
            session_ids=sids,
            run_ids=rids,
            session_labels=labels,
            interactive=interactive,
            exclude_checkpoints=args.no_checkpoints,
        )
