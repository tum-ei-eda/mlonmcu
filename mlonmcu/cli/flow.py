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
"""Command line subcommand for invoking the mlonmcu flow."""

import sys

from mlonmcu.context.context import MlonMcuContext
import mlonmcu.platform.lookup
import mlonmcu.cli.load as load
from mlonmcu.models import get_frontends
from mlonmcu.flow import get_frameworks, get_backends
from mlonmcu.session.postprocess import get_postprocesses
from mlonmcu.feature.features import get_available_feature_names
import mlonmcu.cli.tune as tune
import mlonmcu.cli.build as build
import mlonmcu.cli.compile as compile_  # compile is a builtin name
import mlonmcu.cli.run as run
from mlonmcu.cli.common import add_flow_options, add_common_options, add_context_options


def get_parser(subparsers, parent=None):
    """ "Define and return a subparser for the flow subcommand."""
    parser = subparsers.add_parser(
        "flow",
        description="Invoke ML on MCU flow",
        parents=[parent] if parent else [],
        add_help=(parent is None),
    )
    parser.set_defaults(func=handle)
    add_common_options(parser)
    add_context_options(parser)
    add_flow_options(parser)
    subparsers = parser.add_subparsers(dest="subcommand2")  # this line changed
    load.get_parser(subparsers)
    tune.get_parser(subparsers)
    build.get_parser(subparsers)
    compile_.get_parser(subparsers)
    run.get_parser(subparsers)
    from mlonmcu.cli.execute import get_parser as get_execute_parser

    get_execute_parser(subparsers)


def handle_list_components(args):
    with MlonMcuContext(path=args.home, deps_lock="read") as context:
        if args.list_targets:
            platform_targets = mlonmcu.platform.lookup.get_platforms_targets(context=context)
            mlonmcu.platform.lookup.print_targets(platform_targets)
        if args.list_platforms:
            platform_names = mlonmcu.platform.lookup.get_platform_names(context=context)
            mlonmcu.platform.lookup.print_platforms(platform_names)
        if args.list_frontends:
            print("Frontends:")
            for name in get_frontends().keys():
                print("  - " + name)
        if args.list_frameworks:
            print("Frameworks:")
            for name in get_frameworks().keys():
                print("  - " + name)
        if args.list_backends:
            print("Backends:")
            for name in get_backends().keys():
                print("  - " + name)
        if args.list_features:
            print("Features:")
            for name in get_available_feature_names():
                print("  - " + name)
        if args.list_postprocesses:
            print("Postprocesses:")
            for name in get_postprocesses().keys():
                print("  - " + name)


def handle(args):
    """Callback function which will be called to process the flow subcommand"""
    if any(
        [
            args.list_targets,
            args.list_platforms,
            args.list_frontends,
            args.list_frameworks,
            args.list_backends,
            args.list_features,
            args.list_postprocesses,
        ]
    ):
        handle_list_components(args)
    else:
        if getattr(args, "session", None) is not None and not any(
            getattr(args, name, False) for name in ("resume", "retry", "rerun", "fork")
        ):
            raise ValueError("--session requires --resume, --retry, --rerun or --fork")
        if getattr(args, "fork_until", None) is not None and not getattr(args, "fork", False):
            raise ValueError("--fork-until requires --fork")
        if getattr(args, "rerun", False):
            from .replay import rerun

            return rerun(args)
        if hasattr(args, "flow_func"):
            args.flow_func(args)
        else:
            print("Invalid command. Check 'mlonmcu flow --help' for the available subcommands!")
            sys.exit(1)
