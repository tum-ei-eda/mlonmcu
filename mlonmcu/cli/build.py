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
"""Command line subcommand for the build process."""

from mlonmcu.flow import get_available_backend_names
from mlonmcu.cli.common import kickoff_runs
from mlonmcu.cli.load import handle as handle_load, add_load_options
from mlonmcu.cli.common import flow_context
from mlonmcu.session.run import RunStage, RunInitializer
from mlonmcu.platform.lookup import get_platforms_targets, get_platforms_backends
from .helper.parse import (
    extract_backend_names,
    extract_target_names,
    extract_platform_names,
    extract_config_and_feature_names,
)


def add_build_options(parser):
    # TODO: rename to build_group
    add_load_options(parser)
    build_parser = parser.add_argument_group("build options")
    build_parser.add_argument(
        "-b",
        "--backend",
        type=str,
        action="append",
        choices=get_available_backend_names(),
        help="Backends to use (default: %(default)s)",
    )


def get_parser(subparsers, parent=None):
    """ "Define and return a subparser for the build subcommand."""
    parser = subparsers.add_parser(
        "build",
        description="Build model using the ML on MCU flow.",
        parents=[parent] if parent else [],
        add_help=(parent is None),
    )
    parser.set_defaults(flow_func=handle)
    add_build_options(parser)
    return parser


def _handle(args, context, require_target=False):
    handle_load(args, ctx=context)
    if args.resume or getattr(args, "retry", False) or getattr(args, "fork", False):
        _extend_recovered_runs(args, context)
        return
    backends = extract_backend_names(args, context=context)
    targets = extract_target_names(args, context=context if require_target else None)
    platforms = extract_platform_names(args, context=context)

    new_config, _, _, _ = extract_config_and_feature_names(args, context=context)
    platform_backends = get_platforms_backends(context, config=new_config)  # This will be slow?
    platform_targets = get_platforms_targets(context, config=new_config)  # This will be slow?

    assert len(context.sessions) > 0
    session = context.current_session
    new_runs = []
    for run in session.runs:
        if isinstance(run, RunInitializer) and run.frozen:
            new_runs.append(run)
            continue
        for target_name in targets:
            for backend_name in backends:
                new_run = run.copy(session=session)
                if backend_name is not None:
                    platform_name = None
                    for platform in platforms:
                        candidates = platform_backends[platform]
                        if backend_name in candidates:
                            try:
                                platform_name = platform
                                new_run.add_platform_by_name(platform_name, context=context)
                                break
                            except AssertionError:  # TODO: replace with incompatble error
                                platform_name = None
                                continue
                    # assert (
                    #     platform_name is not None
                    # ), f"Unable to find a suitable platform for the backend '{target_name}'"
                    # assert platform_name is not None

                if target_name is not None:
                    platform_name = None
                    for platform in platforms:
                        candidates = platform_targets[platform]
                        if target_name in candidates:
                            platform_name = platform
                    assert (
                        platform_name is not None
                    ), f"Unable to find a suitable platform for the target '{target_name}'"
                    new_run.add_platform_by_name(platform_name, context=context)
                    new_run.add_target_by_name(target_name, context=context)
                new_run.add_backend_by_name(backend_name, context=context)
                new_runs.append(new_run)

    session.runs = new_runs


def _extend_recovered_runs(args, context):
    """Allow selecting a previously unspecified backend/target, never replacing one."""
    backends = args.backend or []
    targets = args.target or []
    if len(backends) > 1 or len(targets) > 1:
        raise ValueError("Recovery does not expand backend or target sweeps")
    if not backends and not targets and not args.platform:
        return
    session = context.current_session
    for run in session.runs:
        if backends and run.backend_name not in (None, backends[0]):
            raise ValueError("Recovery cannot change a saved backend")
        if targets and run.target_name not in (None, targets[0]):
            raise ValueError("Recovery cannot change a saved target")
        if args.platform and run.platform_names and set(args.platform) != set(run.platform_names):
            raise ValueError("Recovery cannot change saved platforms")
        platforms = run.platform_names or extract_platform_names(args, context=context)
        if backends and run.backend_name is None:
            candidates = get_platforms_backends(context)
            platform = next((name for name in platforms if backends[0] in candidates[name]), None)
            if platform is not None:
                run.platform_names = list(dict.fromkeys([*(run.platform_names or []), platform]))
            run.backend_name = backends[0]
        if targets and run.target_name is None:
            candidates = get_platforms_targets(context)
            platform = next((name for name in platforms if targets[0] in candidates[name]), None)
            if platform is None:
                raise ValueError(f"No platform available for target {targets[0]}")
            run.platform_names = list(dict.fromkeys([*(run.platform_names or []), platform]))
            run.target_name = targets[0]
        if args.platform and not run.platform_names:
            run.platform_names = list(args.platform)


def handle(args, ctx=None, require_target=False):
    if ctx:
        _handle(args, ctx, require_target=require_target)
    else:
        with flow_context(args) as context:
            _handle(args, context, require_target=require_target)
            kickoff_runs(args, RunStage.BUILD, context)
