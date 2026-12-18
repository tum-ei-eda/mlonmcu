# Tune on the CV32E40P Verilator simulator

The `microtvm_cv32e40p` target measures individual TIR kernels using the microTVM CRT timer in the [CV32E40P Project API template](https://github.com/PhilippvK/microtvm-cv32e40p-template). The template generates its firmware from C sources. Use the Relay microTVM build with MetaSchedule and the `tvmaot` backend.

The CORE-V environment template registers the target and pins the template revision. In an existing environment add `microtvm_cv32e40p` under `targets` and the corresponding entry under `repos` from `mlonmcu/resources/templates/corev.yml.j2`. Set `microtvm_cv32e40p.template` explicitly to use an existing checkout, or fetch it with the setup task.

```bash
mlonmcu setup --task clone_microtvm_cv32e40p
```

Build the RPC simulator once using the template's `build-sim.sh`, Verilator and the CV32E40P v1.8.3 RTL. The firmware requires an RV32IM/ILP32 GCC/G++ installation with newlib-nano and a CORE-V assembler and linker with hardware-loop relocation support. The template accepts separate tool prefixes including the trailing hyphen.

```bash
export CV32E40P_DIR=/path/to/cv32e40p_v1.8.3
export CV32_GCC_PREFIX=/path/to/bin/riscv32-unknown-elf-
export COREV_PREFIX=/path/to/bin/riscv32-corev-elf-
template="$MLONMCU_HOME/deps/src/microtvm_cv32e40p"
bash "$template/build-sim.sh"
mlonmcu flow tune toycar --platform microtvm -b tvmaot -t microtvm_cv32e40p \
  -f metascheduler -c microtvm.experimental_tvmc_micro_tune=1 \
  "microtvm_cv32e40p.template=$template/template_project" \
  microtvm.number=1 microtvm.repeat=1 microtvm.min_repeat_ms=0 \
  metascheduler.trials=2 metascheduler.max_parallel=1 metascheduler.timeout=240 \
  tvmaot.target_model=cv32e40p-rv32im run.export_optional=1
```

For a prebuilt simulator set `microtvm_cv32e40p.simulator` to the RPC harness executable. Each candidate gets a separate firmware build, simulator process and RPC session. The firmware converts RTL cycles to seconds at 100 MHz. Multiply each successful database `run_secs` sample by 100,000,000 to recover cycles. The `work_dir.tar` tuning artifact contains the workload database, tuning records and per-task diagnostics. Two trials exercise the flow. Increase the budget for a performance study and measure the complete compiled model separately.
