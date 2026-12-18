"""Run Relay MetaSchedule with a CRT system library on a microTVM Project API target."""

import argparse
import json
from pathlib import Path
import tempfile

import tvm
from tvm import meta_schedule as ms, micro
from tvm.contrib.micro.meta_schedule.local_builder_micro import get_local_builder_micro
from tvm.contrib.popen_pool import PopenPoolExecutor
from tvm.driver.tvmc import frontends
from tvm.driver.tvmc.autotuner import add_tune_args
from tvm.driver.tvmc.pass_config import parse_configs
from tvm.driver.tvmc.target import reconstruct_target_args, target_from_cli
from tvm.driver.tvmc.transform import apply_graph_transforms, parse_graph_transform_args
from tvm.meta_schedule.runner.rpc_runner import RPCRunnerFuture
from tvm.meta_schedule.utils import derived_object


def measure(template, options, artifact, args_info, evaluator):
    with tempfile.TemporaryDirectory() as work:
        project = micro.project.generate_project_from_mlf(template, Path(work) / "project", artifact, options)
        project.build()
        project.flash()
        with micro.Session(project.transport()) as session:
            module = session.get_system_lib()
            # Fill on the target so large weights do not cross the byte-wise RPC transport.
            fill = session._rpc.get_function("tvm.contrib.random.random_fill")
            args = [tvm.nd.empty(shape, dtype, session.device) for _, dtype, shape in args_info]
            for arg in args:
                fill(arg)
            return module.time_evaluator("default_function", session.device, **evaluator)(*args).results


@derived_object
class ProjectRunner(ms.runner.PyRunner):
    def __init__(self, template, options, parallel, timeout, evaluator):
        super().__init__()
        self.pool = PopenPoolExecutor(max_workers=parallel, timeout=timeout)
        self.timeout = timeout
        self.template = template
        self.options = options
        self.evaluator = evaluator

    def run(self, runner_inputs):
        futures = []
        for item in runner_inputs:
            future = self.pool.submit(
                measure,
                self.template,
                self.options,
                str(item.artifact_path),
                [arg.as_json() for arg in item.args_info],
                self.evaluator,
            )
            futures.append(RPCRunnerFuture(future, self.timeout))
        return futures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_tune_args(parser)
    parser.add_argument("--template-dir", required=True)
    parser.add_argument("--project-options", required=True, type=json.loads)
    parser.add_argument("--trials-per-task", dest="trials_single", type=int)
    args = parser.parse_args()
    if args.tasks not in (None, "all") or args.tuning_records:
        parser.error("task filtering and importing prior records are unsupported by the Project API runner")
    target, extra = target_from_cli(args.target, reconstruct_target_args(args))
    if extra or target.kind.name != "c":
        parser.error("this microTVM runner requires a single C target")
    model = frontends.load_model(args.FILE, args.model_format, shape_dict=args.input_shapes)
    mod = apply_graph_transforms(model.mod, parse_graph_transform_args(vars(args)))
    builder = get_local_builder_micro()
    builder.max_workers = args.parallel
    builder.timeout_sec = args.timeout
    evaluator = {"number": args.number, "repeat": args.repeat, "min_repeat_ms": args.min_repeat_ms or 0}
    runner = ProjectRunner(args.template_dir, args.project_options, args.parallel, args.timeout, evaluator)
    # The Relay fork defines DefaultMicro but omits its postprocessor FFI registration.
    space = ms.space_generator.PostOrderApply(
        sch_rules="micro",
        mutator_probs="micro",
        postprocs=[
            ms.postproc.DisallowDynamicLoop(),
            ms.postproc.RewriteParallelVectorizeUnroll(),
            ms.postproc.RewriteReductionBlock(),
        ],
    )
    db = ms.relay_integration.tune_relay(
        mod,
        model.params,
        target,
        str(Path(args.output).parent),
        args.trials,
        max_trials_per_task=args.trials_single,
        num_trials_per_iter=min(args.trials, args.parallel),
        builder=builder,
        runner=runner,
        cost_model=args.metascheduler_model,
        space=space,
        num_tuning_cores=args.parallel,
        opt_level=args.opt_level,
        disabled_pass=args.disabled_pass or [],
        pass_config=parse_configs(args.pass_config),
    )
    if not any(
        record.run_secs and all(0 < float(sec) < 1e9 for sec in record.run_secs)
        for record in db.get_all_tuning_records()
    ):
        raise RuntimeError("MetaSchedule produced no successful device measurements")


if __name__ == "__main__":
    main()
