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
"""Command line subcommand for the load stage."""

from pathlib import Path

from mlonmcu.cli.common import (
    add_common_options,
    add_context_options,
    add_model_options,
    add_flow_options,
    kickoff_runs,
)

from .helper.parse import extract_config_and_feature_names, extract_frontend_names, extract_postprocess_names
from mlonmcu.cli.common import flow_context
from mlonmcu.models import get_frontends
from mlonmcu.models.lookup import apply_modelgroups
from mlonmcu.session.run import ModelLookupError, RunStage, RunInitializer


def add_load_options(parser):
    add_common_options(parser)
    add_context_options(parser)
    add_flow_options(parser)
    add_model_options(parser)
    load_parser = parser.add_argument_group("load options")
    load_parser.add_argument(
        "--frontend",
        type=str,
        metavar="FRONTEND",
        choices=get_frontends().keys(),
        default=None,
        nargs=1,
        help="Explicitly choose the frontends to use (choices: %(choices)s)",
    )


def get_parser(subparsers):
    """ "Define and return a subparser for the load subcommand."""
    parser = subparsers.add_parser("load", description="Load model using the ML on MCU flow.")
    parser.set_defaults(flow_func=handle)
    add_load_options(parser)
    return parser


def _handle(args, context):
    recovering = args.resume or getattr(args, "retry", False) or getattr(args, "fork", False)
    if not args.models and not args.initializer and not recovering:
        raise ModelLookupError("No model or run initializer was supplied.")

    if recovering and (args.models or args.initializer):
        raise ValueError("--resume/--retry/--fork cannot be combined with models or --initializer")

    if recovering:
        selection_options = ("frontend", "feature", "postprocess")
        if any(getattr(args, name, None) for name in selection_options) or any(
            value for name, value in vars(args).items() if name.startswith(("config_gen", "feature_gen"))
        ):
            raise ValueError(
                "Recovery reuses saved component selections; only scheduling/session overrides are supported"
            )

    config = dict(context.environment.vars)
    new_config, features, gen_config, gen_features = extract_config_and_feature_names(args, context=context)
    initializers = []
    for initializer_file in args.initializer or []:
        initializer_file = Path(initializer_file).resolve()
        file_initializers = RunInitializer.from_file(initializer_file)
        initializers.extend(file_initializers)
        for initializer in file_initializers:
            config.update(initializer.config or {})
    # Explicit command-line configuration takes precedence over saved values.
    config.update(new_config)
    session = context.get_session(
        label=args.label,
        resume=args.resume,
        retry=getattr(args, "retry", False),
        config=new_config if recovering else config,
        dest=args.dest,
        session=getattr(args, "session", None),
        fork=getattr(args, "fork", False),
        fork_until=getattr(args, "fork_until", None),
    )
    if getattr(args, "_rerun_label_base", None) and not args.label:
        session.label = f"{args._rerun_label_base}_rerun_{session.idx}"
    from .replay import record_command

    record_command(args, context, session)
    if recovering:
        return
    for initializer in initializers:
        initializer.config = {**context.environment.vars, **(initializer.config or {}), **new_config}
        session.add_run(initializer, ignore_idx=True)
    frontends = extract_frontend_names(args, context=context)
    postprocesses = extract_postprocess_names(args, context=context)
    models = apply_modelgroups(args.models, context=context) if args.models else []
    for model in models:
        if model == "_":
            continue
        for f in gen_features:
            for c in gen_config:
                all_config = {**config, **c}
                run = session.create_run(config=all_config)
                all_features = list(set(features + f))
                run.add_features_by_name(all_features, context=context)  # TODO do this before load.py?
                run.add_frontends_by_name(frontends, context=context)
                run.add_model_by_name(model, context=context)
                run.add_postprocesses_by_name(postprocesses, context=context)  # TODO do this before load.py?


def handle(args, ctx=None):
    if ctx:
        _handle(args, ctx)
    else:
        with flow_context(args) as context:
            _handle(args, context)
            kickoff_runs(args, RunStage.LOAD, context)
